# Third-party notices

The [MIT License](LICENSE) covers the original code of this repository. It does
not cover the following parts, which keep the license of their source.

| Component | Files | License | Changes |
|---|---|---|---|
| [SwinFIR](https://github.com/Zdafeng/SwinFIR) | `src/spectro_nn/core/networks/swin_fir/` | [CC BY-NC-SA 4.0](licenses/SwinFIR-CC-BY-NC-SA-4.0.txt) | Adapted to 3D volumes |
| [SwinIR](https://github.com/JingyunLiang/SwinIR) | `src/spectro_nn/core/networks/swin_ir/` | [Apache-2.0](licenses/SwinIR-Apache-2.0.txt) | Adapted to 3D volumes |
| [NiiVue](https://github.com/niivue/niivue) | `src/spectro_ui/static/niivue-*.umd.js` | [BSD-2-Clause](licenses/NiiVue-BSD-2-Clause.txt) | None |

> [!IMPORTANT]
> The SwinFIR part may not be used commercially, and adaptations of it must be
> shared under the same license. For commercial use, remove `swin_fir/` and its
> registration in the network factory.
