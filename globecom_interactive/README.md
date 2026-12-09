# GLOBECOM 2026 interactive session

*Conditional Drifting Models for Learned Channel Simulation*  
Rick Fritschek and Rafael F. Schaefer, TU Dresden

- `slides_v2.pdf` keeps the original widescreen poster, TU Dresden theme,
  and navigation. The last two pages expand the kernel and condition-wise
  Sinkhorn updates. Build from this folder with `latexmk -pdf slides_v2.tex`.
- `slides.pdf` is the 16:9 presentation for the interactive session. It opens
  on a three-column overview. Click a section to open the method, results
  or outlook. **Sinkhorn example** opens the fixed-input SSPA plot.
  **Model in equations** opens the first math slide from either the overview
  or the method slide. **Sinkhorn equations** opens the second from that
  slide or the Sinkhorn comparison. **Poster** returns to the overview.
  The main walkthrough ends before the two math slides. The links work offline.
- `poster.pdf` is an optional A0 print version. The interactive session uses
  a horizontal 40-inch HDMI screen.

The widescreen deck adapts the TU Dresden TNT poster design from
`poster-latex-template.zip`. The poster class, theme files and logo artwork
match those in `ICMLCN25_Poster.zip` after normalizing TeX line endings.
The outlook comes from the Berlin 6G talk in
`conditional_drifting_models_slides.zip`.

## On site

Bring a laptop with `slides_v2.pdf` loaded locally and an HDMI adapter if needed.
Run the deck full screen with the overview as the default. Every slide shows
the full paper title, both authors and their shared TU Dresden affiliation.
Check in with the session chair in the Exhibit Area at least 15 minutes before
the 45-minute session. Screens are available for testing during refreshment
breaks.

## A short walkthrough

> When you train an encoder and decoder together, you call the channel at
> every training step. With diffusion, each call can mean dozens of denoiser
> evaluations. We use drifting to learn how the received distribution changes
> with the transmitted signal. The result is a differentiable simulator that
> draws each output in one pass and trains without an adversarial loop. The
> question is how much channel fidelity we retain at that sampling cost.
>
> The particle picture shows how attraction to observed samples and repulsion
> from generated neighbors build the training targets in received-signal
> space. The conference variant also weights those interactions by distance
> between transmit vectors. Across the four channels, drifting had the
> lowest output SWD among the one-shot models we tested. Diffusion had the
> lowest SWD overall. For the same GPU batch, diffusion takes milliseconds
> and drifting takes hundreds of microseconds.
>
> The AWGN example shows why we also test the trained communication system.
> The conditioning-aware kernel reduced the symbol error rate compared with
> standard drifting in this run. Diffusion and WGAN still came closest
> to training on the analytic channel.
>
> Kernel drifting weights nearby samples to build its training targets.
> In the follow-up, we compute a balanced transport plan separately at each
> fixed transmit vector. On compact TDL this improves output SWD over both
> kernel variants. The generator still outputs the received signal in one
> pass. The preprint's TDL channel shares the same multipath taps
> across four complex symbols and redraws them for the next block. The
> larger-cloud study uses a memoryless power amplifier and three seeds.
> Its SWD is measured at fixed inputs, separately from the conference output SWD.
> The next slide shows one selected input from the preprint's SSPA figure.
> Repeat the same transmit vector and watch how the received cloud changes
> between joint and condition-wise transport.
>
> Next we want to model evolving fading across blocks and scale to more
> antennas or subcarriers. Amplifier memory adds another challenge because
> nonlinear distortion can depend on the input history.

## Discussion points

- **Why does conditioning matter?** A simulator can match the overall
  received cloud and still associate the wrong outputs with each codeword.
  Our input kernel gives more weight to nearby transmit vectors when
  constructing the drift in received-signal space.
- **How does this relate to W-Flow?** The conference results use kernel
  drifting. The follow-up uses the conditional Sinkhorn field from Han et al.
  [W-Flow, Eq. (36)](https://arxiv.org/html/2605.11755v1#A2.SS3)
- **What runs on each sample?** One generator evaluation for drifting and
  WGAN. The diffusion denoiser runs once per step. The timing scales in the
  presentation refer to complete batches of 512, not single-sample latency.
- **What did the kernel change?** It changed which minibatch neighbors drive
  attraction and repulsion. The architecture stayed the same.
- **What was controlled?** The SWD means use ten training seeds. Model sizes
  and training schedules differ across families. The symbolic AWGN SER
  example uses seed 7 and a single autoencoder configuration.
- **Where is the code?** The QR code links to the
  [public repository](https://github.com/Fritschek/conditional_drifting_models_public).

## Build

From this folder, run `pdflatex poster.tex` and `pdflatex slides.tex` twice
each. The sources, vector figures and logos are included. The conference
SWD, timings and AWGN SER come from the GLOBECOM camera-ready paper. The
follow-up uses the [journal SWD table](../Journal_version/wflow_swd_baseline_table.tex)
and the [later SSPA stability study](../Journal_version/sspa_fresh_results_20261011.md).
The two TDL kernel controls are the means in the
[drift-field audit](../Journal_version/wflow_outlier_audit.md#other-w-flow-generator-metrics).
The Sinkhorn value comes from the corrected condition-wise run reported in the
preprint. All three TDL drifting rows use seeds 7 through 106.
