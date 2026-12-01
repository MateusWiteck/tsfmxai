# Diagram design guide

This guide records how the pipeline figure (`src/pipeline.tex`) was
designed, so that another agent can draw further figures for the same thesis,
slides, banner and press release with the same look and the same method. It
covers the design rules, the palette, the icons, the layout, the TikZ
implementation, the review loop and the preferences the author stated while the
figure was revised.

The reference result is `png/pipeline.png`. Open it before reading further.

All figures are in English, also when they are reused in Portuguese documents.

---

## 1. What the figures are for

The figures are architecture diagrams for a thesis on synthetic pretraining data
for Chronos-2. A reader must be able to see, at a glance:

1. which components exist;
2. what passes from one component to the next;
3. where this project's contribution enters, as opposed to the unchanged base model.

Point 3 drives the colour system (Section 3). Each figure must stay readable
at its printed size: a full-width figure in an A4 thesis is shrunk to roughly
16 cm, and the same PNG is reused in slides and the banner.

## 2. Design principles (as agreed with the author)

These were reached by iteration. Treat them as requirements.

1. **Cards with icons, not boxes of text.** Each component is a white card with a
   short uppercase title and a small, minimal drawing inside. The first version
   of the pipeline used boxes full of sentences, and the author rejected it as
   much harder to understand than the presentation slides. The card-and-icon
   style comes from the slides (`report/slides/js/pipeline_canon.js`, `scene0`).
2. **Icons are schematic, not data.** Use stylised sine waves, trees and bars.
   Do not plot real trajectories inside a diagram. An icon only has to make the
   idea recognisable, such as "a series whose last part is the horizon".
3. **Black frames and black titles.** Every card border and every card title is
   black, including the cards of the components that the project added. Colour
   is reserved for arrows, icons and short labels. Coloured frames were tried and
   rejected because they compete with each other.
4. **One accent colour for the contribution.** Everything added by the project
   (channel embedding, teacher, equation head, auxiliary loss, and the arrows
   between them) uses the same dark orange. Use one tone only. Lighter tints of
   the same orange were tried and rejected because they looked like different
   colours and were hard to read in print.
5. **Minimal text, and only where an icon cannot speak.** Captions under the
   bottom-lane cards were removed because they were not understood. What
   remains:
   - tiny grey labels that name parts of an icon ("AR dependencies",
     "KernelSynth", "discarded / context / horizon", the method names);
   - two-line captions in the top-lane cards, where the operation is abstract
     ("frozen encoder: equation → vector $s_j$");
   - bold labels on connectors (Section 7).
6. **Connector labels must state what travels on the arrow**, in plain words. The
   label "executed equation" was rejected as unclear. It became "stabilized
   equation of each channel". Both target arrows start with "target:", so they
   read as a pair.
7. **No mathematical symbols that a reader has to decode inside icons.** The
   symbol "$+e_j$" next to the token grid was read as an error term. It became an
   orange dot with "+" per row and a small legend "• channel embedding". Symbols
   are acceptable in captions and connector labels, where they are introduced by
   words ("teacher vector $s_j$").
8. **The figure must be faithful to the code.** Check every claim against
   `src/tsfmxai/`. Example: `src/tsfmxai/models/chronos2_equation.py` shows that
   the equation head pools the context tokens of each channel and outputs a
   skeleton embedding and a log noise scale. The figure therefore shows both
   $\hat s_j$ and $\log\hat\sigma_j$, and the noise-scale target comes from the
   generator record rather than from the teacher. The first draft of the
   author's sketch had the teacher producing every target, and that was corrected.
9. **Use the free space and keep the figure compact.** The colour legend sits in
   the empty top-left corner, wrapped to four short lines. Card spacing and the
   vertical gaps were reduced until the figure was about 2.8:1. A smaller canvas
   means larger elements once the figure is scaled to the page width.

## 3. Palette

All colours are defined as RGB in `src/diagram_style.tex`, which every figure
inputs. Use these names; do not define colours inside a figure.

| Name | RGB | Hex | Use |
|---|---|---|---|
| `accent` | 176, 62, 0 | `#B03E00` | **The single orange for the contribution.** Darker than `ours`, so it stays readable in print and as thin lines |
| `datadraw` | 60, 100, 150 | `#3C6496` | **Blue: data, forecasts and attention.** Horizon segments, KernelSynth waves, forecast band and median, attention arrows, the forecast-target arrow |
| `inkc` | 60, 60, 60 | `#3C3C3C` | Dark grey for neutral icon strokes: trees, past series, context curves |
| `titlec` | 140, 140, 140 | `#8C8C8C` | Grey for the small labels inside cards |
| `basefill` | 232, 232, 232 | `#E8E8E8` | Fill of tokens and other neutral solids |
| `teal` | 20, 130, 120 | `#148278` | Shield outline and check mark (stabilisation) |
| `tealsoft` | 215, 240, 236 | `#D7F0EC` | Shield fill |
| `depgreen` | 30, 100, 45 | `#1E642D` | Dependency arrows inside a series icon (a value's own past and another channel). A distinct hue so that they do not read as data (blue) or as a contribution (orange) |
| `ours` | 204, 85, 0 | `#CC5500` | Kept **only** for the "discarded" label |
| `oursfill` | 253, 235, 220 | `#FDEBDC` | Pale orange band marking the discarded initial history |

The shared file also defines the styles `flow` (black), `oursflow` (orange),
`datflow` (blue), `conn` (bold connector label), `lab` (small grey label) and
`pill` (loss pill), and the macros listed in Sections 5 and 6. There is no
longer a node style named `ours`, so the name clash described in Section 12
cannot recur, but keep writing `fill=`/`draw=` explicitly.

### Colour semantics

- **Black:** structure (card frames, card titles, the main data-flow arrows, loss pills).
- **Dark grey (`inkc`):** neutral content of icons.
- **Blue (`datadraw`):** what the model reads or predicts about the series (horizon,
  forecast, attention) and the forecast target.
- **Orange (`accent`):** what this project added, and the auxiliary target.
- **Teal:** only the stabilisation shield, so that it does not look like a contribution.
- **Dark green (`depgreen`):** only the dependency arrows inside a series icon.
- **Pale orange band:** only the discarded initial history. It was approved as
  it is; leave it unchanged.

Rule: a new figure gets at most these hues. When a component belongs to the
contribution, mark it with `accent` arrows or icons, never with a coloured frame.

## 4. Typography

- Sans-serif for the whole figure: `\renewcommand{\familydefault}{\sfdefault}`
  with `\usepackage[T1]{fontenc}` and `\usepackage{lmodern}`. Mathematical symbols stay in the default math font.
- Card titles: `\scriptsize\bfseries`, uppercase, black, top-left at
  `(0.22, -0.2)` from the card's north-west corner. A title that does not fit
  breaks into two lines (`MECHANISM\\STABILIZATION`). Card titles are left-aligned
  (`align=left` on the title node).
- Labels inside icons: `\scriptsize` in `titlec`, or `\tiny` when they sit on an
  arrow (the attention labels).
- Captions inside top-lane cards: `\footnotesize`, black, centred, text width 2.9 cm.
- Connector labels: `\footnotesize\bfseries`, in the colour of their arrow.
- Loss pills: `\footnotesize`, two lines ("auxiliary\\loss").
- Hyphenation is disabled in every node (`diagram_style.tex` sets
  `\hyphenpenalty=10000`). Break lines by hand instead.

## 5. Components

### Card

```latex
% \card{name}{x}{y}{width}{height}{border colour}{TITLE}
\newcommand{\card}[7]{%
  \node[draw=#6, fill=white, rounded corners=6pt, line width=1pt,
        minimum width=#4cm, minimum height=#5cm, anchor=south west, inner sep=0pt] (#1) at (#2,#3) {};
  \node[anchor=north west, font=\scriptsize\bfseries, text=black, inner sep=0pt, align=left]
    at ($(#1.north west)+(0.22,-0.2)$) {#7};}
```

The card is an empty node anchored at its south-west corner, so all icon
coordinates are absolute and predictable. The border argument is always `black`.

### Caption inside a card (top lane only)

```latex
\newcommand{\cardcap}[3][inkc]{\node[font=\footnotesize, text=#1, align=center,
  text width=2.9cm, anchor=south] at ($(#2.south)+(0,0.18)$) {#3};}
```

Do not call this macro `\cap`, because that name is already a LaTeX math command.

### Loss pill

A plain node, not a card: `draw=black, rounded corners=8pt, line width=1pt,
minimum width=2.1cm, minimum height=1.1cm`, two-line text. The pills sit in one
column to the right of the heads. Each pill receives exactly two arrows: the
prediction from the left and the target from above or below.

## 6. Icon library

Every icon is a few TikZ paths. Reuse them as they are, so that the figures stay
consistent with each other.

| Icon | Meaning | How it is drawn |
|---|---|---|
| **Tree** (`\treeicon{x}{y}{scale}{colour}`) | A symbolic equation (AST) | Five nodes: root, two children, two grandchildren under the right child. White-filled circles, radius 0.11, 0.8 pt strokes in `inkc` |
| **Irregular wave** | A KernelSynth channel | `0.28 sin(330x) + 0.12 sin(900x)` over 1.1 cm, 1.1 pt, `datadraw` |
| **Shield with check** | Stabilisation of the mechanism | Flat shoulders that dip slightly at the centre, curved sides meeting in a point, an inner rim 0.08 cm inside (`teal!60`, 0.5 pt), and a round-capped check mark (1.6 pt). Scaled 0.78 |
| **Three stacked curves** | A multivariate series | Three sines with different amplitudes and frequencies. The context part is `inkc!70`, and the last 1 cm is thicker and blue (horizon). A pale orange band covers the start (discarded history), with a dashed blue vertical line where the horizon begins. One example of dependencies: on the middle curve, a value at time $t$ (white dot) receives two short dark-green (`depgreen`) arrows, one from an earlier point of the same curve (bent arrow, its own past) and one from an earlier point of the top curve (another channel). Only one example, to suggest the idea |
| **Token grid** | Encoder tokens | 4 rows (channels) × 4 columns (patches). Each token is a rounded rectangle 0.40 × 0.30, fill `basefill`, outline `black!60` at 0.6 pt. On the left of each row: an orange dot and a "+", which mean that the channel embedding is added to every token of that row. A double-headed blue arrow above the grid reads "time attention", and a vertical one on the right reads "group attention" (rotated, `\tiny`, white background so the arrow appears interrupted by the text) |
| **Forecast fan** | Quantile forecast | The past sine in `inkc`, then the **same sine continued** as a dashed blue median, inside a blue band (`datadraw!20`) that widens linearly with the horizon, plus a dotted vertical line at the forecast origin. A straight median with a triangular band was rejected as unnatural |
| **Bars** (`\vectoricon{x}{y}{colour}`) | An embedding vector | Six bars, heights 0.55, 0.25, 0.75, 0.40, 0.65, 0.30, width 0.12, pitch 0.17. The same colour (`accent`) is used for the teacher vector and the equation-head estimate. The caption carries the hat that distinguishes them |
| **Tree → bars** | The teacher encodes an equation into a vector | Tree icon, short orange arrow, bars |

## 7. Arrows: one standard

Every arrow is **0.8 pt** thick, and every figure draws arrows only with the styles
defined in `src/diagram_style.tex`. Never set `line width`, `thick` or a tip by hand in
a figure: mixed thicknesses and tip sizes were the reason the generator figure's
arrows looked inconsistent.

| Style | Tip | Use |
|---|---|---|
| `flow` (black) | Stealth 2.2 mm | Main data flow between cards |
| `oursflow` (orange) | Stealth 2.2 mm | Flow between cards that exists because of the project's additions; dashed for the auxiliary target |
| `datflow` (blue) | Stealth 2.2 mm | Data flow between cards (KernelSynth trajectories); a dashed `flow` with `draw=datadraw` carries the forecast target |
| `iconarrow` | Stealth 1.6 mm, bending | Any small arrow inside a card or icon; set the colour with `draw=` |
| `dep` (green) | Stealth 1.6 mm, bending | A dependency between channels or on a channel's own past |
| `chain` (green, dashed) | Stealth 1.6 mm, bending | An indirect dependency through an intermediate channel |
| `attn` (blue, two heads) | Stealth 1.6 mm both ends | Time and group attention directions; label it with a node in style `attnlab` |

**Legend swatches must match what the figure draws.** Show an arrow in the legend only
when that colour appears as an arrow in the figure. In `generator_internals` blue marks
lines and nodes (KernelSynth channel, horizon), so its swatch is a blue line with a blue
node; an arrow swatch there sent the reader looking for a blue arrow that does not exist.

Tip size follows the arrow's scale: card-to-card arrows use the 2.2 mm tip, arrows
inside icons use the 1.6 mm tip. A 2.2 mm tip on a 0.5 cm icon arrow is mostly head.

Geometry rules for small arrows:

- An icon arrow needs a visible shaft: keep at least about 0.5 cm between its ends
  (the Shao--Wu example nodes were moved apart for this reason).
- A labelled arrow must be longer than its label plus both heads (the group-attention
  arrow in the pipeline was lengthened so the line shows on both sides of the text).
- Curved arrows use the bending tip and enter the target head-on.
- **Self-loops** leave and re-enter a node at symmetric angles, for example
  `(Y.115) to[out=115, in=65, looseness=7] (Y.65)`. Using the `north west`/`north east`
  anchors with different `out`/`in` angles makes the tip hit the node from the side.

Rules:

- Use orthogonal routes (`|-`, `-|`). Avoid diagonal arrows.
- Targets come from above or below and predictions from the left, so a loss pill
  never receives two arrows on the same side.
- Connector labels go at `pos=0.25` of an elbow, which places them on the long
  horizontal segment. They are bold and use the arrow's colour.
- The arrow from an element of one lane to another starts at the card edge
  (`fix.north`, `enc.north`) and ends at the middle of the target card's side.

## 8. Layout

Two horizontal lanes:

- **Bottom lane: the data and the forecast.** Synthetic system → mechanism
  stabilization → series generator → shared encoder → forecast head → quantile loss.
- **Top lane: the label.** Teacher (above the series generator) and equation head
  (above the forecast head), then the auxiliary loss.

Current geometry, in centimetres (x, y of the south-west corner; width × height):

| Card | x | y | w × h |
|---|---|---|---|
| Synthetic system | 0 | −1.25 | 3.4 × 2.95 |
| Mechanism stabilization | 4.0 | −1.25 | 2.7 × 2.95 |
| Series generator | 7.3 | −1.25 | 4.6 × 2.95 |
| Shared encoder | 12.5 | −1.25 | 3.5 × 2.95 |
| Forecast head | 16.6 | −1.25 | 3.0 × 2.95 |
| Teacher | 7.3 | 2.25 | 4.6 × 2.35 |
| Equation head | 16.6 | 2.25 | 3.0 × 2.35 |
| Loss pills | centre x 21.4 | y aligned with the card centres | 2.1 × 1.1 |

The gap between cards is about 0.6 cm, and the gap between the lanes is 0.55 cm.
The series generator and the teacher sit inside `\begin{scope}[xshift=-0.3cm]`,
because they were moved left to make room for the encoder. If you change their
position, change the shift rather than every coordinate.

When a figure is too wide or too tall, take the space from the components with
the least content first. Here the stabilization card was narrowed and the shield
made smaller, so that the encoder icon could grow.

## 9. Language

Figures are drawn in English only. An earlier version kept English and
Portuguese labels in one source; it was removed at the author's request, and
the Portuguese exports were deleted. Do not reintroduce translated copies.

## 10. Folders and build

```text
report/diagrams/
├── README.md, DESIGN.md
├── src/diagram_style.tex   shared colours, styles, card and icon macros
├── src/<name>.tex          one standalone figure per file (edit these)
├── pdf/<name>.pdf          vector export for LaTeX (generated)
└── png/<name>.png          300 dpi export for Office files, slides, web (generated)
```

- Build: `bash scripts/build_diagrams.sh` (all) or `bash scripts/build_diagrams.sh pipeline`.
  The script compiles from `src/`, so `\input{diagram_style}` resolves there.
- Never edit `pdf/` or `png/` by hand.
- LaTeX auxiliary files go to `outputs/diagrams_build/`, which Git ignores. A
  failed build prints the log path. Read the line after `!` in that log.

## 11. Review loop

The design was reached by about fifteen short iterations. Each one followed the
same loop:

1. Edit the TikZ source.
2. Rebuild and **look at the PNG**. Each review fixed at least one overlap,
   clipped word or crowded label that was not visible from the code.
3. Check, in this order:
   - text that overflows a card or touches a border;
   - labels that collide with arrows or with each other;
   - arrows that are not exactly horizontal or vertical (align the centres);
   - icons that touch the title or the caption;
   - consistency of colour and font size across cards;
4. Report to the author what changed and what was left as it was.

## 12. TikZ pitfalls met on this figure

- **A style and a colour with the same name.** `diagram_style.tex` defines a
  node *style* called `ours`. Writing `\fill[ours]` or `\draw[ours]` applies the
  style (fill, border and text width) instead of the colour. This produced
  outlined bars and a filled wedge under a curve. Always write `fill=accent`,
  `draw=accent` or `color=...` explicitly.
- **`\cap` is already defined.** It is the math intersection symbol. Name macros
  distinctively (`\cardcap`).
- **Backslashes in automated edits.** A Python edit that wrote `\\[2pt]` produced
  `\[2pt]`, a display-math opener, and broke the build. After any scripted edit,
  search the file for `\[` and confirm that line breaks still read `\\`.
- **`fit` with computed points.** `fit=(a)($(b)+(0,1)$)` failed. Define the point
  first with `\coordinate` and fit to its name.
- **`label=` with math or line breaks** failed to parse. Put such text in a
  separate node positioned with `above=… of`.
- **`\mathbb` needs `amssymb`.**
- **Text on an arrow.** Give the label `fill=white` so that the arrow looks
  interrupted by it, and make the arrow longer than the text, or the arrowheads
  disappear under the label.
- **Arrow tips on curved arrows.** With a normal tip, the end of a curve meets
  the tip from the side and the head looks crooked. Use a bending tip,
  `-{Stealth[length=1.6mm, bend]}`, which needs the `bending` library (loaded in
  `src/diagram_style.tex`), and a gentle curve set with `out=`/`in=` angles.
- **Math spacing in centred, fixed-width nodes stretches.** Wrap formulas in
  `\mbox{$…$}`.

## 13. Stated preferences of the author

- Prefers figures that resemble the slides: visual, minimal, with icons.
- Wants every card frame and title in black, and no coloured frames.
- Wants one consistent orange that reads well in print, and no tints of it.
- Accepts small grey labels inside icons, but not captions that restate the card
  title in other words.
- Wants connector labels in bold and in plain language.
- Asked that the "discarded" band and label stay exactly as they are.
- Likes the legend in an empty corner, wrapped, rather than as a full-width
  footer.
- Wants every figure in English only, and the folder kept tidy (sources, PDFs and PNGs apart).
- In the series-generator icon, wants a single example of the dependencies of a
  generated value (its own past and another channel), not arrows everywhere.

## 14. The three figures and how to add a new one

All three figures follow this guide.

| Figure | Orange means | Notes |
|---|---|---|
| `pipeline` | the auxiliary-supervision variant | Two lanes; the reference design |
| `chronos2_modification` | the channel embedding and the equation head | A zoom card (one token of channel 3), the encoder card with a 3 × 4 token grid whose highlighted token is the zoomed one, two head cards, and a "why" card with the example equation $x_{3,t}=a\,x_{3,t-1}+b\,x_{1,t-3}+\varepsilon_t$ that sends the dashed target arrow to the equation head. The legend sits in the empty bottom-left corner |
| `generator_internals` | the recorded equation and what it enables | Six numbered sampling steps in the bottom lane: topology (channels as nodes, dependencies as green arrows, self-loops for the own past), channel family (KernelSynth or equation, 50 %), stabilization rule (reads another channel → Shao–Wu; self-only → Jacobian or Heaps), equation and noise (the sampler's ranges), simulation (X → Y → Z with a dashed chain arrow), training window (96 + 96). Top lane: recorded equations → direct vs chain dependence → uses. Every number in it comes from `src/tsfmxai/generators/` and `configs/experiments/prior_baseline_frozen.json`; recheck them if the configuration changes |

The meaning of orange is stated in each figure's legend, because it differs
slightly between figures: it always marks what the recorded equation or the
project adds, and nothing else.

To add a figure:

1. Copy the preamble of an existing figure (`\documentclass[tikz,border=6pt]{standalone}`
   and `\input{diagram_style}`).
2. Lay out black-framed cards on the lane grid of Section 8. Reuse the icons of
   Section 6 before drawing new ones; add a new icon to `src/diagram_style.tex` as a
   macro when a second figure needs it.
3. Put the legend in an empty corner and say what orange and blue mean in that figure.
4. Build, look at the PNG, and fix overlaps.
5. Add the figure to the table in `README.md`.
