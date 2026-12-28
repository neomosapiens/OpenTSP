# The browser playground (opentsp-web) and the website (opentsp-site). The builds need the Rust target wasm32-unknown-unknown.

# Build the static site into target/web.
web-build:
    ${PYTHON:-python3} opentsp-web/build.py

# Build the site and serve it on this machine.
web-serve port="8080": web-build
    ${PYTHON:-python3} -m http.server --bind 127.0.0.1 --directory target/web {{port}}

# The page's own logic, and the WebAssembly simulator against the native tools on every program case.
web-test: web-build
    cargo build --release -p ots-asm -p tsp-iss
    node --test opentsp-web/tests/model.test.mjs opentsp-web/tests/lessons.test.mjs opentsp-web/tests/explain.test.mjs opentsp-web/tests/usage.test.mjs opentsp-web/tests/memory.test.mjs opentsp-web/tests/compare.test.mjs opentsp-web/tests/picture.test.mjs opentsp-web/tests/parity.test.mjs

# The built page in Chromium (Playwright).
web-page-test: web-build
    node --test opentsp-web/tests/page.test.mjs

# Leaves the site with the example in target/web. OPENTSP_TINYSTORIES is the directory of the checkpoint (opentsp-web/tinystories.py); without it the weights are synthetic.
# The whole-model example against the numerical reference and the native simulator, and in the page.
web-story-test:
    #!/usr/bin/env bash
    set -euo pipefail
    source "${OPENTSP_TOOLCHAIN:-$HOME/.local/opt/opentsp-toolchain}/env.sh"
    if [ -n "${OPENTSP_TINYSTORIES:-}" ]; then kind=(--checkpoint "$OPENTSP_TINYSTORIES"); else kind=(--synthetic 1); fi
    "$PYTHON" opentsp-web/tinystories.py "${kind[@]}"
    "$PYTHON" opentsp-web/build.py --tinystories target/tinystories
    cargo build --release -p tsp-iss
    node --test opentsp-web/tests/story.test.mjs
    node --test --test-name-pattern "writes a story|begins the story" opentsp-web/tests/page.test.mjs

# Supply the two pinned original files in target/tang8m, or point OPENTSP_TANG8M at their directory.
web-tang-test: web-build
    node --test opentsp-web/tests/tang.test.mjs
    OPENTSP_TANG8M="${OPENTSP_TANG8M:-target/tang8m}" node --test --test-name-pattern "TinyStories-8M" opentsp-web/tests/page.test.mjs

# The website: the homepage (opentsp-site) with the playground in it, into target/site.
site-build:
    ${PYTHON:-python3} opentsp-site/build.py

# Build the website and serve it on this machine.
site-serve port="8080": site-build
    ${PYTHON:-python3} -m http.server --bind 127.0.0.1 --directory target/site {{port}}

# The recorded run, the links and the numbers of the homepage, and the page in Chromium (Playwright).
site-test: site-build
    OPENTSP_WEB=target/site/playground node --test opentsp-site/tests/site.test.mjs
