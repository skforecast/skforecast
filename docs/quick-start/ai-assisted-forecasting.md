# Using AI assistants with skforecast

Skforecast provides machine-readable context files so that AI coding assistants (ChatGPT, Claude, Gemini, GitHub Copilot, Cursor, and others) can generate **accurate, up-to-date code** for time series forecasting.


## Which option do you need?

| You want | Use |
|----------|-----|
| A coding agent that writes forecasting code in your project | The [skforecast skills](#install-skforecast-context-in-your-agent) |
| The forecast of a CSV file, without writing code | The [MCP server of skforecast-ai](../skforecast-ai/skforecast-ai.md#use-it-from-your-coding-agent) |
| Help from a chat assistant (ChatGPT, Claude, Gemini) | The [context file](#quick-start-provide-the-context-to-an-llm) |

With the skills, the agent learns to use skforecast and writes the code: you can add your own variables, models and data sources. With the MCP server, the agent calls tools that profile the file, choose a forecaster, backtest it and forecast. Deterministic rules take every decision, not the language model, and each result comes with the skforecast script that produced it.

If your forecast depends on a variable whose future values you do not know, such as the weather, use the skills.

With the skills, also add [one line to the instructions of your project](#tell-your-agent-to-use-skforecast), so that the agent chooses skforecast.


## Quick start: provide the context to an LLM

If your AI assistant can access web pages, paste the following URL into the chat:

```
https://skforecast.org/latest/llms-full.txt
```

If your assistant cannot browse URLs, open the file and paste or upload its contents instead.

This single file contains the core API reference, forecaster APIs, workflow examples, and best practices. It gives AI assistants enough context to help you with skforecast while reducing hallucinations about deprecated methods or wrong parameter names.

**Example prompt:**

> Using the context from https://skforecast.org/latest/llms-full.txt, create a ForecasterRecursiveMultiSeries with LightGBM, fit it on a DataFrame with 3 series, and run backtesting with conformal prediction intervals.

Starting a new problem? [Which forecaster should I use?](choose-a-forecaster.md) gives you a tested script for your kind of data, and a prompt to hand it to your assistant.


## IDE integration

If you clone or open the skforecast repository in an AI-enabled IDE that supports repository context files, the assistant can load the relevant context from the repo:

| IDE / Tool | File loaded | How |
|------------|-------------|-----|
| **VS Code + GitHub Copilot** | `.github/copilot-instructions.md` | Used as repository instructions by Copilot |
| **Claude Code** | `AGENTS.md` | Read from the project root |
| **OpenAI Codex / Aider** | `AGENTS.md` | Read when the tool supports the AGENTS.md convention |
| **Cursor** | `AGENTS.md` | Can be used as project context when supported or configured |

These files contain the same core content: project structure, all forecasters, code style, and testing conventions.


## Install skforecast context in your agent

The files above are only loaded when the skforecast repository itself is open. To give your coding agent the same knowledge while you work in **your own project**, install the skforecast [workflow skills](#workflow-skills) or connect a documentation server. Pick the option that matches your tool:

=== "Claude Code"

    The skills are published as a Claude Code plugin. Run these commands inside Claude Code:

    ```
    /plugin marketplace add skforecast/skforecast
    /plugin install skforecast@skforecast
    ```

    The 17 skills become available as `skforecast:<skill-name>` and Claude loads the relevant one on demand, for example when you ask it to forecast a series or to set up backtesting. Update them with `/plugin marketplace update skforecast`.

=== "Cursor, Copilot, Codex, Gemini CLI and others"

    Any agent that supports the [Agent Skills](https://agentskills.io) format can use the skills. The open source [`skills`](https://github.com/vercel-labs/skills) CLI copies them into the right folder for your agent (requires [Node.js](https://nodejs.org)):

    ```bash
    # Install in the current project (asks which agents to install to)
    npx skills add skforecast/skforecast/skills

    # Install for a specific agent, available in all your projects
    npx skills add skforecast/skforecast/skills --agent cursor --global

    # Install only some skills
    npx skills add skforecast/skforecast/skills --skill forecasting-single-series --skill prediction-intervals

    # Update to the latest published skills
    npx skills update
    ```

=== "Manual copy"

    Without Node.js, copy the [`skills/`](https://github.com/skforecast/skforecast/tree/main/skills) folder of the repository into the skills directory of your agent (for example `.claude/skills/` for Claude Code; check the documentation of your agent for the exact location):

    ```bash
    git clone --depth 1 https://github.com/skforecast/skforecast.git
    mkdir -p .claude/skills
    cp -r skforecast/skills/* .claude/skills/
    ```

=== "Context7 (MCP)"

    Skforecast is indexed in [Context7](https://context7.com/skforecast/skforecast), a documentation server for coding agents that works with any [MCP](https://modelcontextprotocol.io) client. Once the Context7 MCP server is [installed in your agent](https://github.com/upstash/context7#installation), ask for it explicitly:

    > Create a multi-series forecaster with LightGBM and backtest it. Use context7 with the library `/skforecast/skforecast`.

    The agent retrieves up-to-date documentation snippets together with a short list of rules that prevent the most common mistakes (deprecated class names, missing frequency in the index, intervals expressed as percentiles instead of quantiles).

=== "Any other LLM"

    Paste `https://skforecast.org/latest/llms-full.txt` into the chat, as described in the [quick start](#quick-start-provide-the-context-to-an-llm). It contains the API reference and the 17 skills in a single file and works with any assistant.

!!! note

    The plugin, the `skills` CLI and Context7 read the `main` branch of the repository, so the installed skills always describe the **latest released version** of skforecast. If you work with an older version, mention it in your prompt.


### Tell your agent to use skforecast

A coding agent often solves a forecasting problem with the libraries it knows best, even if skforecast is installed. To make it use skforecast, add this line to the instructions file at the root of your project: `AGENTS.md`, or `CLAUDE.md` if your agent reads that one.

```
For time series forecasting, use skforecast (`pip install skforecast`).
```

The line tells the agent which library to use, and the skills teach it how to use it well: add both.


## What's included in the context

The AI context covers:

- **Choice of forecaster**: when to use `ForecasterRecursive` vs `ForecasterRecursiveMultiSeries` vs `ForecasterRnn` vs `ForecasterFoundation`, etc.
- **All 9 forecaster types**: constructors, `fit()`, and `predict()` methods including parameters and defaults.
- **Model selection**: `backtesting_forecaster`, `bayesian_search_forecaster` and other hyperparameter optimization methods, `TimeSeriesFold`, `OneStepAheadFold`, and their multi-series variants.
- **Statistical models**: `Arima`, `Sarimax`, `Ets`, `Arar` wrapped by `ForecasterStats`.
- **Deep learning**: `ForecasterRnn` with `create_and_compile_model`, LSTM/GRU architectures.
- **Foundation models (zero-shot)**: `FoundationModel` + `ForecasterFoundation` with Chronos-2, Chronos-3, TimesFM 2.5/3.0, Moirai 2.0, TabICL, TabPFN-TS, T0, Nori, TS-ICL, Timestral, TiRex-2, TimeH2O, ChakraTS, and ci-proto backends.
- **Feature engineering**: `CalendarFeatures`, `RollingFeatures`, custom features, and exogenous variables (all built into skforecast, no extra dependency).
- **Feature selection**: `RFECV`, `SelectFromModel` for lags, window features, and exogenous variables.
- **Drift detection**: `RangeDriftDetector` and `PopulationDriftDetector` for production monitoring.
- **17 specialized workflow skills**: step-by-step guides for common tasks, loaded on-demand by advanced AI agents.


## Workflow skills

Skforecast includes 17 modular **skills**, self-contained guides that AI agents can load on demand when a user asks about a specific topic. Each skill covers a complete workflow with decision trees, code examples, and common pitfalls.

| Skill | What it covers |
|-------|----------------|
| `choosing-a-forecaster` | Which forecasters to compare first on a new problem, and which class fits each kind of data |
| `autocorrelation-and-lag-selection` | ACF/PACF analysis with `skforecast.stats` to choose candidate `lags` |
| `feature-engineering` | `CalendarFeatures`, `RollingFeatures`, custom features, exogenous variables |
| `forecasting-single-series` | From the data file to the saved forecast: compare a baseline, LightGBM and Chronos-3 with backtesting, keep the best one, and add intervals |
| `forecasting-multiple-series` | Global model with `ForecasterRecursiveMultiSeries`: encoding, dict input, multi-level predictions |
| `foundation-forecasting` | Zero-shot forecasting with `ForecasterFoundation`: Chronos-2, Chronos-3, TimesFM 2.5/3.0, Moirai 2.0, TabICL, TabPFN-TS, T0, Nori, TS-ICL, Timestral, TiRex-2, TimeH2O, ChakraTS, ci-proto |
| `baseline-forecasting` | Simple baselines with `ForecasterEquivalentDate` (equivalent-date / seasonal-naive / moving-average) to benchmark ML models |
| `metric-selection` | Choosing point, probabilistic, and multi-series aggregated metrics |
| `backtesting-configuration` | `TimeSeriesFold` parameters: refit, gap, fold stride, initial train size |
| `hyperparameter-optimization` | Grid, random, and Bayesian search with `TimeSeriesFold` and `OneStepAheadFold` |
| `feature-selection` | `RFECV`, `SelectFromModel`: optional trim of lags, window features, and exog |
| `prediction-intervals` | Bootstrapping, conformal prediction, quantile regression, interval calibration |
| `statistical-models` | `ForecasterStats` with `Arima`, `Sarimax`, `Ets`, `Arar`: auto-ARIMA, seasonal config |
| `deep-learning-forecasting` | `ForecasterRnn` with Keras: `create_and_compile_model`, LSTM/GRU architectures |
| `drift-detection` | `RangeDriftDetector` and `PopulationDriftDetector` for production monitoring |
| `troubleshooting-common-errors` | Frequent mistakes AI assistants make with skforecast and their corrections |
| `complete-api-reference` | Full method signatures and availability matrix for all forecasters |

These skills are bundled into `llms-full.txt`. AI agents that support the [Agent Skills](https://agentskills.io) spec (Claude Code, GitHub Copilot, Cursor, Codex, Gemini CLI, and others) can also load them individually: see [Install skforecast context in your agent](#install-skforecast-context-in-your-agent).

The table follows the same reading order as `llms-full.txt`: decide → analyse inputs → build → benchmark → evaluate and tune → refine → specialist paths → operate → reference.


## Context files overview

| File | Audience | Description |
|------|----------|-------------|
| [`llms-full.txt`](../llms-full.txt) | Any LLM user | Complete context: API + 17 workflow skills |
| [`llms.txt`](../llms.txt) | LLMs with web search | Public index with links to all documentation sections |
| `.github/copilot-instructions.md` | Contributors (VS Code) | Auto-injected into GitHub Copilot |
| `AGENTS.md` | Contributors (Claude Code, Codex, Aider) | Standard agent context file |
| [`skills/`](https://github.com/skforecast/skforecast/tree/main/skills) | Agents supporting Agent Skills | 17 workflow skills, installable with the Claude Code plugin or `npx skills` |
| `.claude-plugin/marketplace.json` | Claude Code users | Publishes `skills/` as the `skforecast` plugin |
| `context7.json` | Context7 (MCP) users | Controls what Context7 indexes and the rules it gives to agents |

The context files are **auto-generated** from maintained source files (`tools/ai/llms-base.txt`, `llms.txt`, `tools/ai/ai_context_header.md`, and `skills/`) to ensure they stay in sync with the library. They are regenerated on every release.


## Tips for better results

1. **Always provide the context URL**: Without it, LLMs may hallucinate methods that don't exist or use outdated API names (e.g., `ForecasterAutoreg` instead of `ForecasterRecursive`).
2. **Be specific about your forecaster**: Mention which forecaster you're using. Parameter names and defaults differ across forecasters.
3. **Mention the version**: Say "skforecast 0.29.0" so the LLM doesn't mix advice from older versions.
4. **Validate the output**: AI-generated code is a starting point. Use backtesting or an appropriate holdout evaluation to verify model performance.
