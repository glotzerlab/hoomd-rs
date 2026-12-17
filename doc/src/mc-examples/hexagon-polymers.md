# Hard-shape polymers

<script type="module">
import init from './hexagon-polymers.js'
{{#include ../../scripts/init-wasm-canvas.js}}
</script>
{{#include ../../scripts/canvas.html}}

## Overview

* Objective: Demonstrate the use of bonds to form chains of hard particles.
* File: `hoomd-rs/examples/mc-examples/hexagon-polymers.rs`
* Run interactively
  ```shell
  cargo run --release --features bevy --example hexagon-polymers
  ```
* Run in batch mode to write `hexagon-polymers.gsd`
  ```shell
  cargo run --release --example hexagon-polymers
  ```

## Complete Code

```rust,ignore
{{#rustdoc_include ../../../examples/mc-examples/hexagon-polymers.rs:all}}
```
