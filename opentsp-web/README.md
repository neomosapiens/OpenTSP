# OpenTSP playground

[Run the TinyStories-8M FPGA binary](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories-8m) · [Try the 3M editor example](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories)

The playground runs OpenTSP programs in a browser tab. The page assembles `.ots` text and executes it on the Rust [instruction-set simulator](../opentsp-iss/README.md), compiled to WebAssembly: every cycle is worked out on the reader's own machine, and a line under the chip says so and counts the cycles. The program stands on the left and the chip on the right. While the run plays, the lines that execute light up, and so do the units of the chip and the values on its streams. The page then lists the results and the problems, each at its source line. The site is a directory of static files. Programs and data stay in the browser: there is no server part, and the page stores nothing.

![The playground with the TinyStories example: an opening is typed, the model writes the story on, and the program and the chip light up where it works](../docs/media/tinystories-playground.gif)

The screencast shows the [3M editor example](#whole-model-example) at its original speed. [Run TinyStories in your browser](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories).

## Build and serve

Install the [shared prerequisites](../docs/installation.md) and the WebAssembly target of the active Rust toolchain. From the repository root:

~~~bash
rustup target add wasm32-unknown-unknown
just web-serve
~~~

`just web-serve` builds the site into `target/web` and serves it at <http://127.0.0.1:8080>. The browser must support WebAssembly SIMD, `DecompressionStream` with `deflate-raw`, and `color-mix()` and `:has()` in style sheets.

To host the site, run `python3 opentsp-web/build.py --out DIR` and copy `DIR` to any static web server, at any path. The editor runs entirely from that directory. An online model run also requests the chosen checkpoint from Hugging Face. The **Copy link** button needs HTTPS or `localhost` to reach the clipboard; elsewhere the page shows the link to copy. `--single FILE` also writes the site as one HTML file that opens from disk, without a server. The Tang page is included in directory builds only.

## Use

- The menu loads an example. **Run**, or Ctrl+Enter, runs the program; **Stop** ends a long run.
- **Program** holds the [assembly source](../opentsp-arch-spec/docs/assembly.md) for the profile `ref` or `mini`. Mistakes are marked while you type, run-time diagnostics after a run.
- **Data** holds the data sheet described below.
- The program follows the run. A line lights up in the cycle in which its instruction executes, in the color of its unit: blue in the west of the chip, red in the east. In a cycle without one, the lines that executed last stay marked, fainter. The program scrolls along until you scroll it yourself; **Follow the run**, or a step in time, takes it back. A run that plays faster than 60 cycles a second is shown three times a second, so that it can be read.
- **In this cycle**, under the program, lists what executes and what waits. An instruction that a queue fetched from memory during the run has no line in the program and is marked as such.
- The chip shows the same cycle. A block of light is a value in the stream register that holds it at the start of the cycle, with a trail to where it came from: blue values run east, orange ones west. A unit lights up where it executes, and its name and instruction stand at the edge of the chip.
- **Chip** opens the view from above. A cell at the top is an instruction queue; below, every stream has a row, and a value written in the cycle is an outline. While a run plays fast, the light is the share of the cycles in which the unit worked. Select a cell for the next instruction of its queue, or a value for its lanes. The line below the view names the machine profile of the program and its sizes; open it for the units, the memory and the latencies.
- Both pictures of the chip are renders made by `scene.py`: the units have their places and widths, what is inside them is an illustration, and the values are drawn by the page. They are not photos or a layout of a chip.
- A panel (**Chip**, **Results**, and **Story** with the whole-model example) lies over the chip, beside the program. Its button or Escape closes it. On a narrow screen the chip is above the program, and a panel covers both.
- After a run the page shows the simulation speed: the cycles divided by the time of the simulation alone, without assembling and drawing. A run of less than a millisecond is too short to time. The first run in a tab is slower than the next ones.
- The slider at the foot of the page is the whole run: a thread for every queue in use, with a stitch where it executes. The cycle is set with the slider, its number, the step buttons or **Play**, or by selecting a line number of the program, a cycle of a problem or a place in the schedule.
- The panel **Results** has tabs. **Results**, **Problems**, **Utilization** and **Schedule** cover the whole run. **Memory** follows the cycle, and **Compare** is about two runs. A problem says in plain words what happened and how to repair it, and gives the specification's text of its code. For a run the page works the cause out from the recording: which value was missing, when it passed, which line sent it, or which two lines collided. In a loop that moves its stream or its address, and past the end of the recording, it gives the general explanation of the code. In a guided lesson the repair opens on request. **Utilization** shows how much each unit works: the share of the cycles in which at least one of its queues executes an instruction, the same for its average and its busiest queue, and every queue on request, for the whole run, for the stages of one name together, or for a group of stages. **Memory** shows what every slice holds after the cycle in view: a map of the slices, and under it the words of one of them, each with its contents, the cycle that wrote it, and the program's name for it. The program line that wrote it is there too, unless the instruction was itself fetched from memory. Going to a cycle stops a story that is being written. **Compare** sets the run in view beside the last run of another program, or beside one that you kept: the cycles, whether the words that both runs show are the same, the cycles of each stage when both programs name theirs, and the share of the cycles in which each unit works. It warns when a run ended early, had problems, or used other data or another chip, and it can open the earlier program again. Kept runs last as long as the page is open. The schedule has a row for every queue that acts or waits.
- A program can name its stages in comments, anywhere in the text: `; stage @cycle=926: Layer 1 / Softmax` begins a stage at cycle 926 that lasts until the next one, and the part before ` / ` groups stages. The cycle is the one in which the instructions run, which can be long after that of their bundle. The page then shows a map of the run under the slider and in the schedule, with a menu and buttons to jump to the first instruction of a stage, and **Stages** adds up the cycles and instructions of the stages of one name. To the assembler these lines are comments.
- After an edit, the last run stays in view, dimmed, until the next one.
- **Copy link** makes a link that holds the program and its data after the `#`, a part of the address that browsers do not send to the server. An example that was not edited is linked by its name, such as `#example=late`. A program too long for a link of 60,000 characters is saved as files instead. A link loads its program and leaves it to the reader to run it.
- **Open**, or dropping files on the page, reads programs (`.ots`), data sheets (`.txt`), objects (`.elf`) and weight packages (`.safetensors`), several at a time when they belong together. A program starts with an empty data sheet unless one is opened with it. A sheet or weights alone go to the program in the editor. A weight package of more than 256 KiB stays a file beside the data sheet; its tensors fill the externs of the same names, and a line of the sheet wins over them.
- **Save** writes the program, the data sheet, the object, and the input and the output of the simulator.
- Edits last as long as the page is open. The browser asks before it leaves edits that were neither saved nor put into a link.

The data sheet fills SRAM before cycle 0 and names the words to show and to check after the run:

~~~text
x = i8 3                          ; every lane of the extern x
4:0x10 = i8 ramp 0 1              ; slice 4, address 0x10: 0, 1, 2, ...
0:8 1:8 2:8 3:8 = f32 random 7    ; four words: the byte planes of one vector
y = hex 00 01 02                  ; bytes; the lanes not given are zero
H dma 0 1 2 3                     ; a host line of the reference harness
show 44:0x9 as i8
expect 44:0x9 = i8 7
~~~

The types are `hex`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `f16` and `f32`. A type of several bytes takes one word per byte plane, plane 0 first.

## Guided lessons

**Guided lessons** opens five short tasks for newcomers: bring a word to another slice, let two values meet, chain two vector instructions, repeat an instruction, and complete one layer of a neural network. Each starts with a program that does not do its task yet. After every run that ends, the page runs the program again on numbers that it does not show, and ticks the goals of the lesson by that second run. A lesson has hints, a solution that can be shown and put away again, and a way back to the start. The page keeps the program of each lesson and the ticks as long as it is open. A link such as `#example=lesson-meet` leads to one lesson.

`examples/lessons` holds the lessons: `index.json` has their order, texts, goals and hints, and a lesson `NAME` has the program `NAME.ots`, the solution `NAME.solution.ots`, the data sheet `NAME.txt` and the sheet with the other numbers `NAME.check.txt`. The result is what the `expect` lines of both sheets say; `within` adds a limit of cycles. `tests/lessons.test.mjs` checks that every solution meets the goals with both sheets and that no lesson starts solved.

## TinyStories-8M on Tang

[Open TinyStories-8M in the Playground](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories-8m) or choose **8M · TSPC** in the editor. The browser runs the [TSPC image used on the Tang Mega 138K Pro](../docs/fpga-prototype.md#a-complete-request) on the Rust ISS with a simulated sequencer and DDR. The program performs both lookups, all eight GPT-Neo blocks, attention and KV updates, the 50,257-way vocabulary projection and greedy first-index selection. The browser handles text, file loading and display. No FPGA connection is required.

### Start a sequence

1. Keep **Once upon a time** and **8** for the board example, or type your own opening. Press **Run 8M**. On the first online run, allow about 114.5 MB for the [original model and tokenizer](https://huggingface.co/roneneldan/TinyStories-8M/tree/8612e3b15c66ffa94eaa6ee0de5c96edd2d630af). A verified image stays in memory for reuse in the tab.
2. **Run 8M** follows the live simulator. **Hold** keeps the viewer on the current launch while generation continues. **Go live** returns to it. **Pause** in the header stops the sequencer at a launch boundary. **Resume** continues from there.
3. To control execution from the beginning, choose **Step** instead. Boot opens at ISS cycle zero. Use the arrows beside **Play** for one cycle in either direction. Crossing the last recorded cycle in this mode runs exactly one more launch. Playback follows the chosen speed across restarts.
4. **Example** restores the board inputs. **New run** returns to setup. After a completed run, **Write on** adds the number of outputs set in **Story & model files** while keeping the same KV state. With N input tokens, up to 257 − N outputs fit. A returned ID consumes a position only when fed back. The stop ID is 50256.
5. For the board example, boot costs 234 cycles. The first three inputs take 479,071 cycles each. The fourth produces the first prediction. Eight decode steps take 1,342,860 cycles each. The expected total is 12,180,327 architectural cycles. **Results** shows the IDs, image digest and final 2 MiB KV digest. Compare them with the [run record](../docs/tang138k-run.json) or save the launch report. A matching run ends in “a little girl named Lily”.

### Read the two timelines

- **Overall** follows the whole sequence in architectural cycles. The colors distinguish prefill, decode and the output head. Select a token, a layer or a specific launch. A generated token chip and the **LM head** shortcut take you to the vocabulary projection. **Latest** returns to the most recent launch.
- **Cycle** is local to one ISS launch. It starts at zero and includes ingress FIFO priming, up to 256 ticks. During prime the overall cursor stays at the restart boundary. Each launch adds its last ISS cycle minus the number of prime ticks to the board total. The start of the next launch shares that overall boundary. Step with the arrows to see both sides of a restart.
- The left pane lists instructions in execution order, including repeats and fetched text. Click one to see its execution cycle. **Queue words** shows the original little-endian text at byte offsets within an initial queue. **In this cycle** also lists stalls, dispatches, DMA and writes. Open **Chip** to inspect queue activity or choose a value and see its lanes.
- The schedule, utilization and memory panes in **Results** follow the selected launch. A preload is a word carried across a restart. The simulator displays architectural events. See the [board measurement](../docs/fpga-prototype.md#measured-performance) for the physical clock, stalls and DMA cost on the FPGA.
- The [launch overview](https://neomosapiens.github.io/OpenTSP/playground/tang/) is also available. Its grid has one column per launch and one row per queue. Switch between initial text size and ISS dispatch counts, and save per-queue statistics without rendering every cycle.

The LM head includes the 27 `rank` and `contract` launches from 130 to 156. It consumes 810,445 architectural cycles, about 60.4% of a decode step. Launch 157 sends the selected ID. The 118-launch prefill prefix ends at the last required KV write. It skips the LM head.

### Open the actual binary

Choose **Local files** or drop files on the Playground in 8M mode. Local mode makes no model requests. A local web server or HTTPS is required for the simulator and digest checks.

| Files selected together | Behavior |
|---|---|
| `image.bin` and `tokenizer.json` | Run the TSPC image directly with text input and output. |
| `image.bin` | Use decimal token IDs, separated by spaces or commas. The example input is `7454 2402 257 640`. |
| `pytorch_model.bin` and `tokenizer.json` | Bind the pinned checkpoint to the same linked code without downloading anything. |

Use the [native IR-0 through IR-4 build](../opentsp-compiler/tspc/docs/tang/README.md#reproduce-the-tinystories-8m-example) with `--mxm32 --end-token 50256`. The Tang page accepts the qualified 41,286,816-byte deployment at SHA-256 `dafb69993a458567d7d18238b935984f7d0821c66f2495e21183a86735217192`. A different schedule or weight revision requires its own qualification. The regular editor continues to accept assembly, ELF and separate Safetensors weights.

### How the binary runs

[The linker](../opentsp-compiler/tspc/_indexed_io.py) places the boot, prefix and decode lists and header at the end of the binary. [The image loader](../opentsp-fpga/crates/tang-sim/src/image.rs) reads these lists, initial IQ text, layer fields, DMA loops, indexed addresses and lane masks. [The session](crates/tsp-iss-web/src/tang.rs) retains one `tang_sim::Board` in the simulator worker. The board uses the two-superlane [FPGA profile](../opentsp-fpga/config/tang138k.json) and the same chip restart, ingress and egress logic as the [native package runner](../opentsp-fpga/crates/tang-sim/src/lib.rs). The Rust session feeds the selected ID back on later steps. It does not accept a replacement ID during decode.

The viewer keeps one complete [ISS recording](crates/tsp-iss-web/src/record.rs) at a time. At full speed it refreshes at display rate. Every launch remains available through the [restart history](../opentsp-fpga/crates/tang-sim/src/history.rs). The history keeps the last SRAM store and the original DDR vector before the first overwrite of each changed address in each launch. A seek restores the requested inputs on an independent ISS and re-executes the same queue images. It leaves live DDR, the token cursor and the KV cache intact. A partial recording is rejected.

The [test fixture](tests/data/tang138k) holds a compressed suffix beginning at byte 40,766,208, the locations of 108 tensor spans, six broadcast constants and the KV interval. The full image, original checkpoint and KV bytes stay outside the repository. The [online loader](site/tang/image.js) verifies both source files before reading fixed float spans. It never executes pickle data. It fills the same byte planes and f16 tiles as the compiler, including the padded last vocabulary row. Both paths must pass the full image digest before boot. The board record supplies comparison digests and display labels only. An ID is returned by the sequencer's output vectors.

### Reproduce the tests

With Node.js, Playwright, the shared toolchain and the WebAssembly target installed, run these commands at the project root. For offline use put the pinned files in `target/tang8m` and omit the download command.

~~~bash
python3 opentsp-web/tang8m.py --download
just web-tang-test
~~~

The tests compare the full statistics digest of 1,618 non-boot launches, IDs, architectural cycles and KV. They compare all six ISS tables and DMA for boot and every launch in reverse order, check the KV digest again, reject corrupt images and exercise a different story opening. With the original external TSPC package available, set `PKG` to its directory to compare the binary and split-file readers, including initial queue words and state after every token.

~~~bash
TANG_TEST_PACKAGE="$PKG" cargo test --release -p tang-sim --test image -- --include-ignored
python3 opentsp-web/tang8m.py --package "$PKG" --out target/tang8m-fixture
cmp target/tang8m-fixture/layout.json opentsp-web/tests/data/tang138k/layout.json
gzip -dc target/tang8m-fixture/tspc.code.gz | cmp - <(gzip -dc opentsp-web/tests/data/tang138k/tspc.code.gz)
~~~


## Whole-model example

The menu can hold a complete language model: a GPT-2 with 8 layers and 3 million parameters, trained on short stories. One run of the program is one decode step on one chip, about 16,000 cycles: all layers, the final normalization and the output head. The model writes as soon as the example is chosen, until the cache of 64 tokens is full or the story ends. **Stop writing** holds it, **Next word** in the panel **Story** runs the model once more, and **Write on** or **Run** lets it go on. Between two runs the page does the work of a host: it takes the likeliest token, adds its embedding to that of the position, and files the new keys and values into the cache. It writes all of that into the data sheet.

In the panel **Story** a reader types an opening of up to 48 tokens. The page splits it as GPT-2 does, and the same program reads it one token a run, with an empty cache, before the model writes on. The example holds the 7,680 tokens whose embeddings training moved the most, enough for simple stories in English; the page names the words of an opening that need others and does not run them. The curly quotes of a phone's keyboard become straight ones.

### Published playground

Select **TinyStories 3M** in the top bar or open [the example directly](https://neomosapiens.github.io/OpenTSP/playground/#example=tinystories). Select **Story** to type an opening. Try “A little dragon wanted a friend. One day” and press **Write this story**. Pause with **Stop writing**, then choose a cycle or inspect the results for any layer.

The [model card](https://huggingface.co/calum/tinystories-gpt2-3M#intended-uses--limitations) specifies research use only. When you choose the example, your browser requests two files from Hugging Face (15.5 MB total). The input and computation stay in this tab. The browser checks both SHA-256 digests, packs the weights into the simulator's memory layout and verifies the complete package against the reference packer's digest. It reuses this package within the tab.

If the download fails, choose **Retry** or **Use local model.safetensors and vocab.json**. Select both [model.safetensors](https://huggingface.co/calum/tinystories-gpt2-3M/resolve/e417318f6fe8533d87dc9ac1baae2df5e739931a/model.safetensors) and [vocab.json](https://huggingface.co/calum/tinystories-gpt2-3M/resolve/e417318f6fe8533d87dc9ac1baae2df5e739931a/vocab.json) from this revision. The local files get the same checks. See the [Pages build instructions](../opentsp-site/README.md#github-pages) to reproduce the public layout. Serve it over HTTPS or localhost for Web Crypto.

### Private build with embedded weights

The weights are not in this repository. Download `pytorch_model.bin` or `model.safetensors` and `vocab.json` of [calum/tinystories-gpt2-3M](https://huggingface.co/calum/tinystories-gpt2-3M) into a directory, then:

~~~bash
source "${OPENTSP_TOOLCHAIN:-$HOME/.local/opt/opentsp-toolchain}/env.sh"
"$PYTHON" opentsp-web/tinystories.py --checkpoint DIRECTORY
python3 opentsp-web/build.py --tinystories target/tinystories
~~~

The site then holds the weights. The authors of the model name no license and state that it is for research use only, not for commercial use: check that before you publish such a site. `--synthetic 1` in place of `--checkpoint DIRECTORY` makes the example with weights of the same shapes and no meaning.

The program comes from the generator of the [TinyStories demonstration](../docs/demos.md#single-chip-tinystories). Its head scores 7,680 of the 50,257 tokens. A token that never occurs in the training text keeps an embedding close to that of the other unused ones, so the tool takes the 7,680 embeddings farthest from the median. It prints whether the whole vocabulary gives the same story; for this checkpoint and prompt it does. Five heads share a softmax call, and the total of a segment takes one trip to the switch unit instead of three. The program names its stages by the cycles at which the generator finished each of them, so the page has a map of the layers. The first data sheet expects the words of the bit-exact numerical reference for every layer.

## Scope

The assembly editor simulates one chip with its links looped back. An editor run stops at 10,000,000 cycles. The separate Tang runner uses a limit per launch. The chip and the schedule end earlier when a run has more than 1,000,000 events or 64 MB of values, and the page says in which cycle; results and problems cover the whole run.

The module drives the machine through the parser and trace writer of the reference-compatible harness, so the native simulator reproduces a run from the same input. With **Simulator input** saved from a program for `mini` as `add.input.txt`, this prints what **Simulator output with trace** holds:

~~~bash
target/release/tsp-iss opentsp-arch-spec/config/mini.json --trace --lint < add.input.txt
~~~

The editor supports `ref` and `mini`. The Tang binary runner loads the pinned `tang138k` profile.

## Test

~~~bash
cargo test --release -p tsp-iss-web
just web-test
just web-page-test
OPENTSP_TINYSTORIES=DIRECTORY just web-story-test
~~~

`cargo test` runs the cases of `tests/programs` through the library and compares golden words, diagnostics and harness output. `just web-test` builds the site and runs every case on the WebAssembly module and on the native assembler, weight packer and simulator, whose input does not come from the module. The harness input, the text of the object and the output must be equal, and the golden results must hold. It checks that every guided lesson can be solved, and the data of the view from above: every vector a memory slice stores is the one shown at that slice in that cycle. It needs Node.js. `just web-page-test` drives the built page in Chromium, from a server and as one file from disk, and needs Node.js with Playwright. `OPENTSP_BROWSER=firefox` or `webkit` selects another browser that Playwright has installed. `just web-story-test` makes the whole-model example, with synthetic weights when `OPENTSP_TINYSTORIES` is not set. It compares every layer, twelve tokens of the story and six after an opening of the reader's with the numerical reference, checks the splitting of text against results of the `tokenizers` package, compares two runs with the native simulator byte for byte, and lets the page write; `just web-page-test` skips that last part for a site without the example. These tests show agreement with the native simulator on those programs. They add nothing to its [assurance](../docs/assurance.md).

## Implementation

`crates/tsp-iss-web` is the simulator as one in-memory call with a C interface. `site` is the page, written as plain JavaScript modules. The logo and the icon come from [`docs/images`](../docs/images). `site/images` holds the two renders of `scene.py`, which needs Blender as a Python module; the build does not. `site/fonts` holds Inter and Geist Mono under the [SIL Open Font License](site/fonts/OFL.txt). `examples` lists the programs of the example menu and holds the lessons. `build.py` puts them together, and `tinystories.py` makes the whole-model example. Objects are compressed by a Rust implementation of Zstandard, because WebAssembly has no libzstd to link: a saved object holds the same sections as one of `ots-asm`, in other bytes.
