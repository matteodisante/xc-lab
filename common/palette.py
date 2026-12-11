"""One palette for every figure of the motion, group and model papers: the same quantity always has the same colour.

Terrains follow the atlas convention for elevation: lowland green, low mountains ochre, high mountains dark
brown. Lightness falls with relief (L* 79, 61, 28), so the order reads in grey and for colour-blind readers.
Grey is kept for references, mixed flights and backgrounds. Never blue or orange for terrains: in the slides
blue/orange mean paraglider/hang glider, and in the group paper they are S and G. In the group paper terrain
goes into panels and colour is S/A/G, so the lowland green never meets A's green in one panel.
LaTeX twin: story/common/palette.tex (same hex codes).
"""

TERRAIN = {"lowland": "#9fd38a", "low": "#c08a3e", "high": "#5e3b1f"}
REGION = {"alps": "#9a9a9a", "pyrenees": "#4d4d4d", "other": "#c9c9c9"}
COAST = "#c2a35a"

# Group paper: solo flights, alone time, group time, and the two gaps.
POP = {"S": "#2a78d6", "A": "#1baf7a", "G": "#eb6834"}
GAP = {"G-A": "#8c2f0f", "A-S": "#1baf7a", "G-S": "#eb6834",
       # groups v2: near miss minus alone (place), group minus near miss (company beyond place), follower minus leader (company within a pair)
       "P-A": "#7f7f7f", "G-P": "#1f8a99", "F-L": "#0b0b0b"}
GAP_MARKER = {"G-A": "o", "P-A": "s", "G-P": "D", "F-L": "^", "G-S": "o", "A-S": "D"}  # P-A is drawn open (white face): it is the placebo

# Courses: open drawn solid, closed dashed, in the terrain colour (a style, so it never clashes with terrain).
COURSE_STYLE = {"open": "-", "closed": "--"}

# Turn-back outcome (motion paper): detour resumes the old heading, return keeps the reversed one.
OUTCOME = {"detour": "#7a5cc2", "return": "#b0303a"}

# Terms of -ln alpha* (route x clock split).
TERM = {"topology": "#5b6f8a", "intermittency": "#d4a017", "inside breaks": "#c9c9c9", "factorization": "#0b0b0b"}

# Reference lines: ballistic (1) and diffusive (1/2).
REF = {"ballistic": "#52514e", "diffusive": "#52514e"}
