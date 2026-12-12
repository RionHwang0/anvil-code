"""Textual stylesheet for the Anvil Code terminal interface."""


ANVIL_CODE_TUI_CSS = """
Screen {
    background: black;
    color: #e5e7eb;
}

Screen > .screen--selection {
    background: #0057ff;
    color: #ffffff;
    text-style: bold;
}

#root {
    height: 100%;
    background: black;
}

#transcript-scroll {
    height: 1fr;
    background: black;
    padding: 0 1;
    scrollbar-size-vertical: 1;
    scrollbar-background: black;
    scrollbar-color: #1f2937;
    scrollbar-color-hover: #374151;
    scrollbar-color-active: #374151;
    scrollbar-corner-color: black;
}

#welcome {
    height: auto;
    width: 100%;
    border: round #3b82f6;
    padding: 0 2;
    margin: 0 0 1 0;
    background: black;
}

.message {
    height: auto;
    background: black;
    color: #e5e7eb;
    padding: 0;
    margin: 0 0 1 0;
}

.user-message {
    background: #1f2937;
    color: #f3f4f6;
}

.system-message {
    color: #cbd5e1;
}

.note-message {
    color: #8b95a5;
}

.assistant-continuation {
    padding: 0 0 0 2;
}

#spinner {
    display: none;
    height: 1;
    padding: 0 1;
    margin: 0 0 1 0;
    color: #8b95a5;
    background: black;
}

#todos {
    display: none;
    height: auto;
    max-height: 12;
    padding: 0 1;
    margin: 0 0 1 0;
    color: #cbd5e1;
    background: black;
}

#steering-queue {
    display: none;
    height: auto;
    max-height: 6;
    padding: 0 1;
    color: #8b95a5;
    background: black;
}

#permission-panel {
    display: none;
    height: auto;
    max-height: 80%;
    border: round #3b82f6;
    padding: 0 1;
    background: black;
    color: #e5e7eb;
}

#permission-body {
    height: auto;
    background: black;
    scrollbar-size-vertical: 1;
}

#permission-body-text, #permission-choices {
    height: auto;
    background: black;
    color: #e5e7eb;
}

#prompt-wrap {
    layout: horizontal;
    height: auto;
    max-height: 12;
    background: black;
    border-top: solid #4b5563;
    border-bottom: solid #4b5563;
    padding: 0 1;
}

#prompt-wrap.mode-acceptEdits {
    border-top: solid #a78bfa;
    border-bottom: solid #a78bfa;
}

#prompt-wrap.mode-autoApprove {
    border-top: solid #fbbf24;
    border-bottom: solid #fbbf24;
}

#prompt-wrap.mode-plan {
    border-top: solid #2dd4bf;
    border-bottom: solid #2dd4bf;
}

#prompt-wrap.mode-bash {
    border-top: solid #f472b6;
    border-bottom: solid #f472b6;
}

#prompt-glyph {
    width: 2;
    height: 1;
    color: #e5e7eb;
    background: black;
}

#input {
    border: none;
    padding: 0;
    background: black;
    color: #f3f4f6;
    height: 1;
    min-height: 1;
    max-height: 10;
    scrollbar-size-vertical: 0;
}

#input:focus {
    border: none;
}

#menu {
    display: none;
    height: auto;
    max-height: 12;
    padding: 0 2;
    background: black;
    color: #cbd5e1;
}

#footer {
    layout: horizontal;
    height: 1;
    background: black;
    padding: 0 2;
}

#footer-left {
    width: 1fr;
    height: 1;
    color: #8b95a5;
    background: black;
}

#footer-right {
    width: auto;
    height: 1;
    color: #8b95a5;
    background: black;
}
"""
