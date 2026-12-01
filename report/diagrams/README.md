# Diagrams

Shared figures for the thesis (`english/`, `brazil_standard/`), the slides,
the banner, the press release and other documentation. All figures are in
English. The visual rules, palette, icons and review method are in
[DESIGN.md](DESIGN.md); read it before drawing a new figure.

```text
report/diagrams/
├── README.md, DESIGN.md      this overview and the design guide
├── src/                      TikZ sources (edit these)
│   ├── diagram_style.tex     shared colours, styles, card and icon macros
│   └── <name>.tex            one standalone file per figure
├── pdf/<name>.pdf            vector export, for LaTeX
└── png/<name>.png            300 dpi export, for Office files, slides and the web
```

`pdf/` and `png/` are generated. Rebuild them after editing a source and never
edit them by hand:

```bash
bash scripts/build_diagrams.sh             # every figure
bash scripts/build_diagrams.sh pipeline    # selected figures
```

LaTeX auxiliary files go to the ignored `outputs/diagrams_build/`.

| Figure | Content | Suggested place |
|---|---|---|
| `pipeline` | Synthetic system, stabilization, series generator, Chronos-2 with the forecast and equation heads, teacher and both losses | Opening of 5.2, full page width |
| `chronos2_modification` | One token of channel 3 with its channel embedding, the encoder token grid with time and group attention, the two heads, and why the channel identity matters | 5.2.E, after the auxiliary target is introduced |
| `generator_internals` | How one training system is sampled, in six numbered steps (topology, channel family, stabilization rule, equation and noise, simulation, training window), and what the recorded equation gives (direct vs chain dependence, teacher target, explanation reference) | 5.2.D, hybrid multivariate system |
| `studies_design` | The three arms; Study A (same updates and windows, corpus prepared outside the clock, reuse per trajectory) and Study B (same 10 h of machine time, generation included, windows, updates and time waiting for data); the same Chronos-2; the zero-shot evaluation sets and metric | 5.3.B, before the transfer results |
| `explainability_benchmark` | Known system → frozen Chronos-2 → attribution grid (channel × lag), compared with the direct parents of the equation; worked example of recovery in the top $k$ | 5.3.D, before the post-hoc results |
| `explainability_simple` | Banner version of `explainability_benchmark`: equation (direct parents), frozen Chronos-2 attribution and the top-2 check, with 4 lags, no secondary captions and larger type | Banner, "Resultados de explicabilidade" (half column) |
| `mechanism_trajectory_window` | One mechanism, two trajectories, three windows; why equal window counts hide different reuse (≈204 windows per LMC-Synth trajectory vs one per system) | Opening of 5.2 with the definitions, or 5.2.F |

In LaTeX: `\includegraphics[width=\linewidth]{../diagrams/pdf/pipeline.pdf}`
(adjust the relative path to the manuscript folder).
