//! Interprets the body of llama.cpp's `GET /props` to work out which thinking
//! controls the loaded model's chat template actually supports.
//!
//! This module is deliberately pure (no I/O, no caching): fetching and caching
//! live in the provider. Every field read here is optional, because the shape
//! of `/props` differs between llama.cpp builds. Observed so far:
//!
//! * b10450: `chat_template_caps.supports_reasoning_effort` (bool) only.
//! * b12977: additionally `reasoning_effort_levels` and
//!   `reasoning_effort_rejected` (both arrays, empty for Gemma 4).
//!
//! Neither build exposes a flag for a boolean thinking toggle, so that case is
//! detected by looking for the `enable_thinking` template variable.

use crate::thinking::ThinkingEffort;
use serde_json::Value;

/// Chat-template variable that llama.cpp forwards from the request's
/// `chat_template_kwargs`; templates such as Gemma 4 and Qwen3 use it to
/// switch thinking on or off.
pub const ENABLE_THINKING_KWARG: &str = "enable_thinking";

/// Levels assumed when a build reports `supports_reasoning_effort: true`
/// without listing which levels it accepts (b10450-style `/props`).
const DEFAULT_EFFORT_LEVELS: [ThinkingEffort; 3] = [
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];

/// The thinking control a llama.cpp model exposes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlamaCppThinkingControl {
    /// The template accepts `reasoning_effort` with these levels (sorted, unique).
    EffortLevels(Vec<ThinkingEffort>),
    /// The template only has an on/off switch (`enable_thinking`), set through
    /// `chat_template_kwargs`.
    Toggle,
    /// No thinking control was found.
    Unsupported,
}

/// Classify a parsed `/props` body.
///
/// Precedence: an explicit non-empty `reasoning_effort_levels` list, then the
/// `supports_reasoning_effort` flag, then the `enable_thinking` template
/// variable, otherwise [`LlamaCppThinkingControl::Unsupported`]. Anything that
/// is missing or malformed falls through to the next rule.
pub fn classify_props(props: &Value) -> LlamaCppThinkingControl {
    let caps = props.get("chat_template_caps");

    let levels = listed_effort_levels(caps);
    if !levels.is_empty() {
        return LlamaCppThinkingControl::EffortLevels(levels);
    }

    let supports_effort = caps
        .and_then(|caps| caps.get("supports_reasoning_effort"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if supports_effort {
        return LlamaCppThinkingControl::EffortLevels(DEFAULT_EFFORT_LEVELS.to_vec());
    }

    let template_has_toggle = props
        .get("chat_template")
        .and_then(Value::as_str)
        .is_some_and(|template| template.contains(ENABLE_THINKING_KWARG));
    if template_has_toggle {
        LlamaCppThinkingControl::Toggle
    } else {
        LlamaCppThinkingControl::Unsupported
    }
}

/// Levels from `reasoning_effort_levels`, minus anything also listed in
/// `reasoning_effort_rejected`. Unknown level names are ignored.
///
/// The exact meaning of `reasoning_effort_rejected` has not been observed with
/// a populated value yet; excluding it is the conservative reading.
fn listed_effort_levels(caps: Option<&Value>) -> Vec<ThinkingEffort> {
    let parse_list = |key: &str| -> Vec<ThinkingEffort> {
        caps.and_then(|caps| caps.get(key))
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .filter_map(|level| level.parse::<ThinkingEffort>().ok())
                    .collect()
            })
            .unwrap_or_default()
    };

    let rejected = parse_list("reasoning_effort_rejected");
    let mut levels: Vec<ThinkingEffort> = parse_list("reasoning_effort_levels")
        .into_iter()
        .filter(|level| !rejected.contains(level))
        .collect();
    levels.sort();
    levels.dedup();
    levels
}

/// Path of llama-server's `/props` endpoint for a provider whose chat path is
/// `base_path` (for example `v1/chat/completions`).
///
/// `/props` is served from the server root, not under `/v1`, so the chat
/// suffix and an optional trailing version segment are stripped while any
/// reverse-proxy prefix is kept: `llama/v1/chat/completions` becomes
/// `llama/props`. A leading slash on `base_path` is preserved.
pub fn props_path(base_path: &str) -> String {
    let leading_slash = base_path.starts_with('/');
    let trimmed = base_path.trim_matches('/');
    let without_chat = trimmed
        .strip_suffix("chat/completions")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let prefix = match without_chat.rsplit_once('/') {
        Some((head, last)) if is_version_segment(last) => head,
        None if is_version_segment(without_chat) => "",
        _ => without_chat,
    };
    let path = if prefix.is_empty() {
        "props".to_string()
    } else {
        format!("{prefix}/props")
    };
    if leading_slash {
        format!("/{path}")
    } else {
        path
    }
}

fn is_version_segment(segment: &str) -> bool {
    segment
        .strip_prefix('v')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Trimmed from a real Gemma 4 template: only the thinking switch is kept.
    const GEMMA4_TEMPLATE: &str = "{%- if (enable_thinking is defined and enable_thinking) \
         or tools -%}{{- '<|turn>system\\n' -}}{%- if enable_thinking is defined and \
         enable_thinking -%}{{- '<|think|>\\n' -}}{%- endif -%}{%- endif -%}";

    const PLAIN_TEMPLATE: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

    #[test]
    fn gemma4_on_b10450_is_a_toggle() {
        // Captured from llama-server build b10450 (no effort-level fields).
        let props = json!({
            "build_info": "b10450-ece963f41",
            "chat_template": GEMMA4_TEMPLATE,
            "chat_template_caps": {
                "supports_reasoning_effort": false,
                "supports_preserve_reasoning": false,
                "supports_tools": true
            }
        });
        assert_eq!(classify_props(&props), LlamaCppThinkingControl::Toggle);
    }

    #[test]
    fn gemma4_on_b12977_is_a_toggle() {
        // Captured from llama-server build b12977 (empty effort-level lists).
        let props = json!({
            "build_info": "b12977-1579b0254",
            "chat_template": GEMMA4_TEMPLATE,
            "chat_template_caps": {
                "supports_reasoning_effort": false,
                "reasoning_effort_levels": [],
                "reasoning_effort_rejected": []
            }
        });
        assert_eq!(classify_props(&props), LlamaCppThinkingControl::Toggle);
    }

    #[test]
    fn effort_flag_without_a_list_offers_low_medium_high() {
        let props = json!({
            "chat_template": PLAIN_TEMPLATE,
            "chat_template_caps": { "supports_reasoning_effort": true }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(vec![
                ThinkingEffort::Low,
                ThinkingEffort::Medium,
                ThinkingEffort::High,
            ])
        );
    }

    #[test]
    fn listed_levels_are_used_verbatim_and_sorted() {
        let props = json!({
            "chat_template": PLAIN_TEMPLATE,
            "chat_template_caps": {
                "supports_reasoning_effort": true,
                "reasoning_effort_levels": ["high", "low", "high"]
            }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(vec![ThinkingEffort::Low, ThinkingEffort::High])
        );
    }

    #[test]
    fn rejected_levels_are_excluded() {
        let props = json!({
            "chat_template_caps": {
                "supports_reasoning_effort": true,
                "reasoning_effort_levels": ["low", "medium", "high"],
                "reasoning_effort_rejected": ["high"]
            }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(vec![
                ThinkingEffort::Low,
                ThinkingEffort::Medium
            ])
        );
    }

    #[test]
    fn none_maps_to_off_and_unknown_levels_are_ignored() {
        let props = json!({
            "chat_template_caps": {
                "reasoning_effort_levels": ["none", "low", "turbo", 7]
            }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(vec![ThinkingEffort::Off, ThinkingEffort::Low])
        );
    }

    #[test]
    fn all_levels_rejected_falls_back_to_the_flag() {
        let props = json!({
            "chat_template_caps": {
                "supports_reasoning_effort": true,
                "reasoning_effort_levels": ["high"],
                "reasoning_effort_rejected": ["high"]
            }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(DEFAULT_EFFORT_LEVELS.to_vec())
        );
    }

    #[test]
    fn effort_levels_take_precedence_over_a_toggle() {
        let props = json!({
            "chat_template": GEMMA4_TEMPLATE,
            "chat_template_caps": { "reasoning_effort_levels": ["low", "high"] }
        });
        assert_eq!(
            classify_props(&props),
            LlamaCppThinkingControl::EffortLevels(vec![ThinkingEffort::Low, ThinkingEffort::High])
        );
    }

    #[test]
    fn missing_caps_object_still_detects_a_toggle() {
        let props = json!({ "chat_template": GEMMA4_TEMPLATE });
        assert_eq!(classify_props(&props), LlamaCppThinkingControl::Toggle);
    }

    #[test]
    fn template_without_any_thinking_control_is_unsupported() {
        let props = json!({
            "chat_template": PLAIN_TEMPLATE,
            "chat_template_caps": { "supports_reasoning_effort": false }
        });
        assert_eq!(classify_props(&props), LlamaCppThinkingControl::Unsupported);
    }

    #[test]
    fn malformed_bodies_are_unsupported() {
        for props in [
            json!(null),
            json!([]),
            json!({}),
            json!({ "chat_template": 5, "chat_template_caps": "nope" }),
            json!({ "chat_template_caps": { "reasoning_effort_levels": "low" } }),
        ] {
            assert_eq!(
                classify_props(&props),
                LlamaCppThinkingControl::Unsupported,
                "body: {props}"
            );
        }
    }

    #[test]
    fn props_path_drops_the_chat_suffix_and_version() {
        assert_eq!(props_path("v1/chat/completions"), "props");
        assert_eq!(props_path("chat/completions"), "props");
        assert_eq!(props_path("v2/chat/completions"), "props");
        assert_eq!(props_path(""), "props");
    }

    #[test]
    fn props_path_keeps_a_reverse_proxy_prefix() {
        assert_eq!(props_path("llama/v1/chat/completions"), "llama/props");
        assert_eq!(props_path("a/b/chat/completions"), "a/b/props");
    }

    #[test]
    fn props_path_preserves_a_leading_slash() {
        assert_eq!(props_path("/v1/chat/completions"), "/props");
        assert_eq!(props_path("/llama/v1/chat/completions/"), "/llama/props");
    }

    #[test]
    fn props_path_ignores_non_version_segments() {
        assert_eq!(props_path("vault/chat/completions"), "vault/props");
        assert_eq!(props_path("v/chat/completions"), "v/props");
    }
}
