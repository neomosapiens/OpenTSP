# OpenTSP website

The homepage of OpenTSP: what the project is, its parts and their status, the research questions, news, and the ways to start. The site includes an [AI-native FPGA case study](#ai-native-fpga-case-study) at `ai-native/` and the [playground](../opentsp-web/README.md) at `playground/`. It is a directory of static files. The homepage loads nothing from other hosts, sets no cookies and works without a server part.

## Build and serve

The build needs what the [playground](../opentsp-web/README.md#build-and-serve) needs. From the repository root:

~~~bash
just site-serve
~~~

This builds the site into `target/site` and serves it at <http://127.0.0.1:8080>. To host it, run `python3 opentsp-site/build.py --out DIR` and copy `DIR` to any static web server, at any path. This default build works without a model download.

## GitHub Pages

The [published site](https://neomosapiens.github.io/OpenTSP/) includes two interactive models. [TinyStories-8M](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories-8m) runs the TSPC binary from the [FPGA case study](https://neomosapiens.github.io/OpenTSP/ai-native/). The Playground shows the live ISS, from boot through token selection. The [launch overview](https://neomosapiens.github.io/OpenTSP/playground/tang/) summarizes queue counts. The case study also has a recorded board replay. [TinyStories 3M](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories) runs the editor's GPT-2 assembly example. Both use the WebAssembly ISS. See the [file and test guide](../opentsp-web/README.md#tinystories-8m-on-tang).

Every push to `main` starts [Publish OpenTSP site](../.github/workflows/pages.yml). It builds the simulator, checks the website in Chromium, compares TinyStories with the native simulator and tests interactive generation. Only the checked `target/site` directory goes to `gh-pages`, the Pages source at its root. The publishing job requests a Pages build if needed and checks the [live source revision](https://neomosapiens.github.io/OpenTSP/revision.txt). To republish the current commit, choose **Run workflow** on [the workflow page](https://github.com/neomosapiens/OpenTSP/actions/workflows/pages.yml) with `main` selected.

To reproduce the published build with the [shared toolchain](../docs/installation.md), run these commands from the repository root.

~~~bash
source "${OPENTSP_TOOLCHAIN:-$HOME/.local/opt/opentsp-toolchain}/env.sh"
export PYTHONPATH="$PWD/opentsp-sw-toolchain/python:$PWD/opentsp-vllm/src:$PWD/opentsp-arch-spec/reference"
"$PYTHON" opentsp-web/tinystories_online.py --download
"$PYTHON" opentsp-web/tang8m.py --download
"$PYTHON" opentsp-site/build.py --tinystories-online target/tinystories-online
cargo build --locked --release -p tsp-iss
export OPENTSP_WEB=target/site/playground OPENTSP_TANG8M=target/tang8m
node --test opentsp-site/tests/site.test.mjs
node --test opentsp-web/tests/story.test.mjs
node --test opentsp-web/tests/tang.test.mjs
node --test --test-name-pattern 'TinyStories|writes a story|begins the story' opentsp-web/tests/page.test.mjs
python3 -m http.server --bind 127.0.0.1 --directory target/site 8080
~~~

Keep `target/checkpoint`, `target/tinystories` and `target/tang8m` private. The [on-demand build](../opentsp-web/README.md#whole-model-example) publishes the OpenTSP program, example data and a layout with empty weight slots. The 8M build includes a weight-free TSPC code fixture. The browser fetches the 8M model only when a reader chooses **Run 8M** without local files.

## Change

`site/index.html` holds the homepage text and `site/style.css` the shared design. When a part of the project changes, change these places together:

- **One system, from model to hardware** links each part to its implementation or guide. Keep experimental capabilities and the RTL subset explicit.
- **What works today** has one row for each part. Use `now` for available parts or `partly` for partial coverage. The `ai-native` panel links the measured system to the case study.
- **Version 0.1 in numbers**: the test compares the numbers with the repository, except the number of chips.
- **News**: the newest entry first.

Repository links lead to [neomosapiens/OpenTSP](https://github.com/neomosapiens/OpenTSP) and files on its `main` branch. The logo and the icon come from [`docs/images`](../docs/images) and Geist Mono from the playground. `site/fonts` holds Host Grotesk under the [SIL Open Font License](site/fonts/OFL.txt).

## AI-native FPGA case study

After `just site-serve`, open <http://127.0.0.1:8080/ai-native/>. The homepage links to this page in the opening section, project status and news. The [story](site/ai-native/index.html) shares the site navigation, footer, fonts and colors. It includes a board diagram, a stream visibility regression and a TSPC compilation example. Keep its paths relative so the site can be hosted below a prefix.

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="../opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="380"></a>

**Sipeed Tang Mega 138K Pro Dock** · Gowin GW5AST-LV138FPG676AC1/I0 · 138,240 LUT4s · 340 block RAMs · 298 DSPs · 1 GB DDR3. The case study follows the 50 MHz core, its 192 KiB on-chip SRAM and the DDR interface through a compiled step. The photo depicts the product. The running unit’s package markings were inaccessible.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt)

The build copies the [board run record](../docs/tang138k-run.json) into `ai-native/run.json`. The [player](site/ai-native/story.js) displays the recorded ID sequence at a slower pace on request. The static page contains the full answer and results even without JavaScript. The record contains no weights, bitstream or board access details. The [FPGA guide](../docs/fpga-prototype.md#measured-performance) describes the request, counter pairs and timing calculation.

When updating the example, capture the input, generated IDs, tokenizer pieces, image, RTL and report identities from the same run. Keep the static answer, rates, resource counts and links in sync. The homepage simulator recording below has its own source and timing.

### Update the hardware views

The product photograph is a local copy from Sipeed's wiki. Keep its [source and MIT notice](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt) with every distribution. The homepage and case study use the same file. Source links can open the vendor pages, but rendering does not request external assets.

The RTL section has six views. The die view uses resource classes from the device data sheet. The [native placement](../docs/images/tang138k-placement.svg), [ball map](../docs/images/tang138k-package.svg) and [timing path](../docs/images/tang138k-critical.svg) use different coordinate systems. The placement SVG has one `data-site` per exported instance. Its fragment IDs select logical owners, for example `#mxm`. The regular link opens the full graphic if scripting is disabled.

In the placement view open **Trace a physical block to the RTL**. The list follows the current owner filter. The buttons point to the first dot multiplier, the first fragment of SRAM bank 0 and the first fragment of pending bank 1. Selecting a mark can change the active owner. The inspector reads the rectangle and title from the same SVG. Keep the title's final field equal to the instance column of the CSV. A controller instance is identified only by its top hierarchy.

For a new build follow [the export procedure](../docs/fpga-prototype-board.md#export-the-placed-hard-blocks). [`placement.py`](placement.py) derives the [site table](../docs/tang138k-placement.csv) from a native `.posp`. Compare the new sites, update the vector drawing, ownership labels and `placement_export` digests together. Treat the bitstream and timing report used on the board as a separate identity until checked. Do not copy absolute machine paths, IP, weights or bitstreams into the site.

### Update the compiler trace

The five IR views follow a single selected compilation. Check the corresponding [bytecode derivation](../opentsp-compiler/tspc/docs/architecture/README.md#inspect-a-derivation). The 158-row chart reads `stage_profile.rows` from the run record. Row `i` supplies the role, ISS cycles, read vectors and written vectors for launch `i`. The ISS stage tag in this program is zero. A vector is 32 bytes. Regenerate the [TSV](../opentsp-compiler/tspc/docs/guide/README.md#5-compare-the-iss-and-rtl) and verify each repetition and the scored prefix before publishing a row series. The chart displays recorded logical work. The output replay and incremental timing panels use the board record.

## Recorded run

The chip at the top plays a run of the simulator: one transformer layer, the program case `model/ts_block_p15.ref`. `site/run.json` says where values are and which units act in each cycle; it holds no weights and no contents of values. `site/chip.js` draws it at 18 cycles a second. After a change of the program or its timing, make the file again:

~~~bash
just web-build
node opentsp-site/record.mjs
~~~

## Test

~~~bash
just site-test
~~~

It builds the site and needs Node.js with Playwright. It checks that the recorded run is current and that each cycle shows the values where the playground shows them. Every link must lead to a file, a heading or a part of the page, though links to other sites are only compared with those of the READMEs. The page runs in Chromium at seven widths from 320 to 1920 pixels, under a path as on a project page: nothing is cut off, no request fails or goes to another host, and the chip plays, pauses and changes its stage. The case study tests recompute the rates, verify profile and machine digests, compare each replay step with the recorded IDs, match physical sites to the placement table and check all stage values. They exercise keyboard access, zoom, layout and the static reading path.
