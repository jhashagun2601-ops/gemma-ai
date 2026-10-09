"""Open WebUI–style Gradio theme.

Gradio's stock look is a form: boxed blocks, visible labels, chunky borders.
Open WebUI is a flat chat product: a dim sidebar, a centred conversation column,
borderless bubbles, and a floating pill input. The gap is mostly *spacing,
borders and radius*, so it is closed with a theme plus a small amount of CSS
rather than by rebuilding the layout.

Theme variables cover what Gradio exposes (334 of them); the CSS below patches
the handful of things it doesn't — bubble geometry, the composer, the sidebar.
"""

import gradio as gr


def owui_theme() -> gr.themes.Base:
    """Flat, neutral, low-contrast theme in the Open WebUI spirit."""
    return gr.themes.Base(
        # Neutral greys; a single accent used sparingly (buttons, focus, links).
        primary_hue=gr.themes.colors.gray,
        secondary_hue=gr.themes.colors.gray,
        neutral_hue=gr.themes.colors.gray,
        font=[
            gr.themes.GoogleFont("Inter"),
            "ui-sans-serif",
            "system-ui",
            "-apple-system",
            "Segoe UI",
            "Roboto",
            "sans-serif",
        ],
        font_mono=[
            gr.themes.GoogleFont("JetBrains Mono"),
            "ui-monospace",
            "SFMono-Regular",
            "Menlo",
            "monospace",
        ],
        radius_size=gr.themes.sizes.radius_lg,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
    ).set(
        # --- surfaces: flat, no drop shadows ---
        body_background_fill="#fafafa",
        body_background_fill_dark="#0f0f0f",
        body_text_color="#0f0f0f",
        body_text_color_dark="#ececec",
        body_text_color_subdued="#6b7280",
        body_text_color_subdued_dark="#9ca3af",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#171717",
        background_fill_secondary="#f4f4f5",
        background_fill_secondary_dark="#1e1e1e",
        # --- borders: hairlines, not the default heavy outlines ---
        border_color_primary="#e5e7eb",
        border_color_primary_dark="#2a2a2a",
        block_background_fill="#ffffff",
        block_background_fill_dark="#171717",
        block_border_width="0px",
        block_border_width_dark="0px",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_border_width="0px",
        block_label_border_width_dark="0px",
        block_label_shadow="none",
        block_label_text_color="#374151",
        block_label_text_color_dark="#d1d5db",
        block_title_text_color="#374151",
        block_title_text_color_dark="#d1d5db",
        block_title_border_width="0px",
        block_title_border_width_dark="0px",
        panel_background_fill="#ffffff",
        panel_background_fill_dark="#171717",
        # --- inputs: the composer should look like a floating pill ---
        input_background_fill="#ffffff",
        input_background_fill_dark="#1e1e1e",
        input_border_color="#e5e7eb",
        input_border_color_dark="#333333",
        input_border_width="1px",
        input_border_width_dark="1px",
        input_radius="24px",
        input_shadow="none",
        input_shadow_focus="0 0 0 2px rgba(120,120,120,0.25)",
        input_shadow_focus_dark="0 0 0 2px rgba(160,160,160,0.30)",
        # --- buttons ---
        button_large_radius="12px",
        button_medium_radius="10px",
        button_small_radius="8px",
        button_large_padding="10px 18px",
        button_medium_padding="8px 14px",
        button_small_padding="4px 10px",
        button_primary_background_fill="#0f0f0f",
        button_primary_background_fill_dark="#ececec",
        button_primary_background_fill_hover="#2a2a2a",
        button_primary_background_fill_hover_dark="#ffffff",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#0f0f0f",
        button_primary_border_color="#0f0f0f",
        button_primary_border_color_dark="#ececec",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#1e1e1e",
        button_secondary_background_fill_hover="#f4f4f5",
        button_secondary_background_fill_hover_dark="#2a2a2a",
        button_secondary_text_color="#374151",
        button_secondary_text_color_dark="#d1d5db",
        button_secondary_border_color="#e5e7eb",
        button_secondary_border_color_dark="#333333",
        button_cancel_background_fill="#ffffff",
        button_cancel_background_fill_dark="#1e1e1e",
        button_cancel_text_color="#dc2626",
        button_cancel_text_color_dark="#f87171",
        button_cancel_border_color="#fecaca",
        button_cancel_border_color_dark="#7f1d1d",
        # --- chat ---
        chatbot_text_size="15px",
        accordion_text_color="#374151",
        accordion_text_color_dark="#d1d5db",
        checkbox_background_color_selected="#0f0f0f",
        checkbox_background_color_selected_dark="#ececec",
        checkbox_border_color_selected="#0f0f0f",
        checkbox_border_color_selected_dark="#ececec",
        slider_color="#0f0f0f",
        slider_color_dark="#ececec",
        link_text_color="#374151",
        link_text_color_dark="#d1d5db",
        link_text_color_hover="#0f0f0f",
        link_text_color_hover_dark="#ffffff",
    )


# --------------------------------------------------------------------------- #
# CSS for what the theme variables can't reach
# --------------------------------------------------------------------------- #
OWUI_CSS = """
/* ---------- shell: full-bleed, no centred card ---------- */
.gradio-container { max-width: 100% !important; padding: 0 !important; }
.gradio-container > .main { padding: 0 !important; }
footer { display: none !important; }

/* ---------- sidebar: dim panel, tight rows ---------- */
#owui-sidebar {
  background: var(--background-fill-secondary) !important;
  border-right: 1px solid var(--border-color-primary) !important;
  padding: 10px !important;
  gap: 6px !important;
}
#owui-sidebar .block { background: transparent !important; border: none !important; }
#owui-brand { font-weight: 600; font-size: 0.95rem; padding: 2px 4px 6px; }
#owui-note { font-size: 0.72rem; line-height: 1.35; opacity: 0.65; padding: 2px 4px; }
#owui-sidebar .wrap { gap: 6px !important; }

/* ---------- header: compact, not a hero banner ---------- */
#owui-header { padding: 14px 0 6px !important; }
#owui-header h2 { margin: 0 0 2px 0 !important; font-size: 1.05rem !important; font-weight: 600 !important; }
#owui-header p { margin: 0 !important; font-size: 0.78rem !important; opacity: 0.7; }

/* ---------- conversation: centred column, airy ---------- */
#owui-chat { border: none !important; background: transparent !important; }
#owui-chat .bubble-wrap { background: transparent !important; padding: 0 6px !important; }
#owui-chat .message-row { margin-bottom: 14px !important; }
#owui-chat .message {
  border: none !important;
  box-shadow: none !important;
  padding: 10px 14px !important;
  line-height: 1.6 !important;
  font-size: 15px !important;
}
/* assistant: flat, no bubble chrome */
#owui-chat .message.bot, #owui-chat .message.assistant {
  background: transparent !important;
}
/* user: soft pill, right-aligned */
#owui-chat .message.user {
  background: var(--background-fill-secondary) !important;
  border-radius: 18px !important;
  max-width: 80%;
}
/* reasoning bubble reads as a quiet aside */
#owui-chat details {
  background: var(--background-fill-secondary) !important;
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 10px !important;
  padding: 8px 12px !important;
  font-size: 0.85rem !important;
  opacity: 0.9;
}

/* ---------- composer: floating pill ---------- */
#owui-composer {
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 26px !important;
  background: var(--background-fill-primary) !important;
  padding: 4px 6px 4px 16px !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
  align-items: center !important;
}
#owui-composer textarea {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  resize: none !important;
  padding: 8px 0 !important;
  font-size: 15px !important;
}
#owui-composer textarea:focus { outline: none !important; box-shadow: none !important; }
#owui-send { border-radius: 50% !important; min-width: 38px !important; height: 38px !important; padding: 0 !important; }

/* ---------- settings: quiet, inline ---------- */
#owui-settings { border: 1px solid var(--border-color-primary) !important; border-radius: 12px !important; }
#owui-settings .block { padding: 4px 0 !important; }
"""

# Header shown above the conversation.
HEADER_HTML = """
<div id="owui-header">
  <h2>Gemma 4 31B Abliterated</h2>
  <p>{model} &middot; 4-bit NF4 on ZeroGPU</p>
</div>
"""
