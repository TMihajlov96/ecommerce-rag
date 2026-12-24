"""Patterns for removing CSS and HTML from product texts."""
import re

# CSS selector made of CSS-looking tokens only (.class, #id, tag names, :pseudo), so normal words before "{" survive
_CSS_TOKEN = r"(?:[.#][\w\-]+|\b(?:body|html|h[1-6]|a|p|div|span|table|thead|tbody|tr|td|th|ul|ol|li|img|b|strong|em|i)\b)(?::[\w\-]+)*"
_CSS_SELECTOR = rf"(?:{_CSS_TOKEN}(?:\s*[,>+~]?\s*{_CSS_TOKEN})*)?\s*"

MARKUP_PATTERNS = (
    re.compile(r"/\*.*?\*/", re.S),                                              # /* CSS comment */
    re.compile(rf"{_CSS_SELECTOR}\{{\s*[a-z\-]+\s*:[^{{}}]*\}}", re.I),          # .x { prop: value; }
    re.compile(rf"{_CSS_SELECTOR}\{{\s*[a-z\-]+\s*:[^{{}}]*$", re.I),            # unclosed rule at the end
    re.compile(r"@(?:media|font-face|import|keyframes)\b[^{};]*(?:\{\s*\}|;)", re.I),  # @media shell left empty
    re.compile(r"\b(?:style|class|id)\s*=\s*(?:\"[^\"]*\"|'[^']*'|(?:[a-z\-]+\s*:[^;<>]*;\s*)+)", re.I),  # style="..."
    re.compile(r"</?(?:br|p|b|i|u|strong|em|font|span|div|ul|ol|li|table|thead|tbody|tr|td|th|h[1-6]|img|hr)\b[^<>]*>"
               r"|<a\s+href[^<>]*>|</a>|\s/br>", re.I),                           # real tag names only, so "<1>" stays
    re.compile(r"\{\{[^{}]*\}\}"),                                               # {{ITEMSHORTDESC}} placeholders
)
