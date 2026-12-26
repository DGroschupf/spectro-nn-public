# `spectro presets`

List experiment presets and config groups (what you can compose from).

The one-stop answer to "what can I type": each `experiment/` preset with its first comment line, then every config group's options.

---

## Synopsis

```
spectro presets [OPTIONS]
```

## Description

This command scans the `configs/hydra` directory and prints out all available presets (groups under `experiment/`) as well as the options available for each configuration group (`model`, `losses`, `data`, etc.). 

Use this to discover what configurations exist before composing an experiment with `spectro train` or `spectro infer-eval`.
