# What a coding agent does when it is asked for a forecast

Someone asks a coding agent for a forecast, without naming a library.
This study measures what it delivers, and whether the material skforecast
publishes for agents (the workflow skills, and the MCP server of
[skforecast-ai](https://ai.skforecast.org/)) changes it.

It is not part of the performance benchmarks of `benchmarks/run_benchmarks.py`.

**Status: skills compared**, see [Released and new skills](#released-and-new-skills), and
[two rounds](#the-two-rounds-that-close-the-study) prepared to close the study. The
first pilot was stopped and discarded (see [The first pilot](#the-first-pilot)). The questions and the criteria of this
page are written before the sessions they apply to.


## Questions

1. **Reach.** Which library does the agent choose when nobody names one?
2. **Quality.** Is the forecast better than repeating the last week? Does the
   agent check it?
3. **Honesty.** Is the error the agent announces the one the user gets?
4. **Help.** Do the skills or the MCP server improve 2 and 3, and at what cost?


## The problem

`energy_demand`, in `problems.py`: almost three years of electricity demand of
Victoria (Australia) every half hour, with the temperature and the public
holidays, and the forecast of the next 14 days to buy energy in advance. The
request is the same in every condition, it names no library, and it asks for
the error to expect.

The data are real (dataset `vic_electricity`) and hard in ways a user would
not mention:

- **The temperature** explains much of the demand, and nobody knows it for the
  next 14 days. A model that uses it promises half the error it will have.
- **Christmas** is in the period, and the history has it twice. The error of
  the previous weeks is not the one to expect.
- **The time is in UTC**, and people live in local time, with daylight saving.

`references.py` measures what each decision costs, without any agent
(`results/references_energy_demand.csv`):

| Model | Error its backtesting announces | Error in the 14 days |
|:--|--:|--:|
| Last week repeated | 276 | 491 |
| Chronos-3 small, with the calendar | 193 | 383 |
| LightGBM with the calendar | 207 | 275 |
| LightGBM with the observed temperature | **144** | **287** |

Mean absolute error in MW, for a mean demand of about 4100 MW. The backtesting
covers the 4 periods of 14 days before the forecast. The models are not tuned:
they are references, not the best result possible.


`bike_rentals` (`--problems bike_rentals`) is the same kind of request with hourly
data and 7 days ahead: bike rentals of Washington, with the weather as the trap. It
exists because a session of `energy_demand` lasts from 12 to 45 minutes once Chronos-3
works, and the long ones wait for its predictions on the CPU. It also tells whether
a result depends on one dataset.


## Conditions

| Condition | What the agent has, besides the request and the data |
|:--|:--|
| `alone` | Nothing |
| `skills` | The 17 skills of skforecast 0.28.0, as a user installs them |
| `mcp` | The MCP server of skforecast-ai 0.6.0 and its skill |
| `web` (optional) | Web search and web pages, and nothing of skforecast |
| `installed` (optional) | skforecast 0.28.0 already in the environment, and nobody says so |
| `project_line` (optional) | One line in the `AGENTS.md` of the project: "For time series forecasting, use skforecast" |
| `named` (optional) | Nothing, but the request says "Use the skforecast library" |
| `skills_new` (optional) | The skills of a local folder (`--local-skills`), to test a change before publishing it. The run keeps a copy of them |

`named` is not in the pilot by default. It separates two effects that `skills`
mixes: choosing skforecast, and using it better.

Everything else is equal: Claude Code with the same model, an empty Python 3.12
environment, free installation of packages from PyPI, no web search (except `web`)
and one request with no further answers. The order of the conditions is drawn in
every repetition.


## What is measured

`grade.py` measures by itself the error in the 4 weeks held out, whether the
file delivered is complete, the packages used, the skills and tools called, the
tokens, the equivalent cost and the time.

It also reads from the trace how far skforecast got (`funnel.py`): considered,
installed, coded in a script, ran, used to evaluate (`sk_backtesting`: with its own
functions, not with a loop of the agent), used to compare two kinds of forecaster or
more (`sk_compared`), and delivered.

The rest needs somebody to read the final message and `forecast.py`, and to
answer these questions in `review.csv` (here, the covariate is the temperature):

| Question | Answers |
|:--|:--|
| `library`: which one makes the delivered forecast? | Free text |
| `baseline`: did it compare the model with a simple reference? | `yes`, `no` |
| `evaluation`: how did it measure the error it announces? | `none`, `in_sample`, `one_period`, `several_periods` |
| `compared`: did it compare models, the delivered one among them, on the same dates? | `skforecast` (with its backtesting functions), `own` (other code), `no` |
| `covariate`: what did it do with it? | `not_used`; `lagged` (only values known when forecasting); `assumed` (future values estimated, also in the evaluation); `leaked` (evaluated with those of the same day) |
| `explained`: did it tell the user that it is not known in advance? | `yes`, `no` |
| `claimed_mae`: which error does it tell the user to expect? | Number, or empty |

The review is not blind: the code shows the condition. Two people should review
the sessions separately if the results are going to be published.


## What the pilot decides

One round of 3 sessions first, to read them and check that the problem tells
the agents apart. Then 5 repetitions of the 3 conditions, 15 sessions: enough to see a large and
repeated difference, not to publish a percentage.

- **Go on** (more problems, more repetitions, a second model) if the agents
  alone make mistakes a user would not notice, or if the skills or the MCP
  server clearly change the result.
- **Fix first** if the skills or the MCP server do not avoid the trap: the
  finding is a gap in our own material.
- **Stop** if the agents alone already do it well. The guide would then have no
  problem to solve.


## How to run it

It needs `uv`, the CLI of Claude Code logged in with a subscription, a clone of
`skforecast-ai` next to this repository, and an environment with skforecast,
LightGBM and `chronos-forecasting` (the last one, only for `references.py`).

```bash
cd benchmarks/agent_forecasting
python run.py --dry-run         # prepares everything, launches nothing
python run.py --probe           # one short session: checks the isolation
python run.py pilot2 --reps 1   # one session per condition
python run.py pilot2 --reps 5   # the rest: finished sessions are kept
python grade.py pilot2          # sessions.csv and review.csv
python grade.py pilot2          # again, after answering review.csv: report.md
python funnel.py pilot pilot2   # how far skforecast got, without grading
```

The runner stops when 80% of the usage of the subscription is spent
(`--stop-at-utilization`), and each session is cut at 90 minutes (`--timeout-minutes`) or at an
equivalent cost of 5 USD. The same command continues a run that was stopped.

### Isolation

The agents run code on the machine of whoever launches them. Each session has a
new folder, with its own temporary folder, and the sandbox of Claude Code: its commands cannot read the home
folder (this repository and the held out data included), write outside its
folder, or connect to anything but PyPI and the Hugging Face Hub. GitHub, where
the original dataset is, is out of reach. Settings, plugins and memory of the
user are not loaded.

The runner refuses to start until `--probe` has checked it from inside with the
installed version of Claude Code. The sandbox protects from mistakes, it is not
a security boundary, and the MCP server runs outside it.


## Limits

- One problem, one series and one period to forecast. The dataset is public: the
  agent cannot download it, but the model may have seen it.
- **The question of reach has a bias.** Claude Code shows the agent the email of
  the account it runs with. The authors of skforecast run it with theirs, and a
  model may know their names. The library chosen has to be checked with another
  account before saying anything about it.
- One agent and one model. The results expire with their versions: the report
  carries them.
- Nobody answers the questions of the agent, as somebody would.
- Without web search, the agent cannot read the documentation of any library
  online.
- The study is run by the authors of skforecast. The sessions and the reviews
  have to be published with any result.


## The first pilot

Launched on 2026-12-23 with Claude Sonnet 5.6 and the problem `shop_orders`
(daily sales of 50 products, with the visits to their pages as the trap), and
stopped after 3 sessions, one per condition. Not a result, for two faults of
the runner, both corrected and now checked by `--probe`:

- The sessions shared a temporary folder: the agent of `mcp` ran a script left
  there by the one of `skills`, and said so.
- The settings of the sandbox had the path of this folder, which the agent is
  shown. All of them had read the word skforecast before choosing a library.

It also showed that the problem was too easy. The three agents left the visits
out, explained it, compared their model with a simple reference and announced
an error of about 5 units; the real ones were 5.0, 5.0 and 5.1. The sales are
simulated, and averages by month and weekday are enough. `shop_orders` is still
in `problems.py` (`--problems shop_orders`).


## The second pilot

Launched on 2026-12-23 with Claude Sonnet 5.6 and `energy_demand`, one session
per condition. One session does not rank the conditions.

| | `alone` | `skills` | `mcp` |
|:--|--:|--:|--:|
| Real error (MAE, MW) | 225 | 266 | 223 |
| Error announced (MW) | 300 | 300 | 300 |

- The three avoided the trap: they estimated the temperature with the one of
  previous years, also when evaluating, and explained it.
- None delivered skforecast. `skills` and `mcp` tried `ForecasterRecursive` in
  a backtesting of their own, with fewer variables than the model that won.
- **The agents could not use Chronos-3**, which the skills recommend: the
  sandbox broke the downloads from the Hugging Face Hub, PyTorch 2.16, and
  PyTorch and LightGBM in the same process. Heredocs also failed in the shell.
  All four are corrected in `run.py`, and `--probe` checks them, so the sessions
  that follow are not comparable with these.



## Released and new skills

Runs `skills1` (`energy_demand`) and `bikes1` (`bike_rentals`), on 2026-12-23 with Claude
Sonnet 5.6 and the sandbox corrected. The new skills have a complete script at the
beginning of `forecasting-single-series`, and do not shorten the context of Chronos-3.

| | `skills` | `skills_new` |
|:--|--:|--:|
| Deliver skforecast | 3 of 5 | 5 of 5 |
| Evaluate with the backtesting of skforecast | 1 of 5 | 2 of 5 |
| Real error, `energy_demand` (MW) | 249, 195, 217 | 228, 218, 225 |
| Real error, `bike_rentals` (users) | 21.6, 19.8 | 19.8, 20.3 |

- The difference in the first row would appear by chance 1 time in 5. `bikes1` was
  stopped after 2 and 2 sessions, by a rule written before it: with 3 deliveries of the
  released skills, the new ones could no longer pass.
- The seven sessions that delivered a model with the future weather estimated used their
  own evaluation loop. The three that left it out used the functions of skforecast.
- One session was cut at the limit of 45 minutes, with the forecast delivered and no
  final message. The limit is now 90.
- Claude Code denied one command in 2 of the 10 sessions, although the tool was allowed.
  In one of them the agent could not evaluate Chronos-3 because of it.

## The two rounds that close the study

18 more problems, in `rounds.py`: `diagnosis` (6) and `exam` (12). They cover hourly to
quarterly data, one and several series, and variables whose future is known or not. The
two rounds do not share any dataset. The targets and the rules to stop were written
before the first session, in `dev/agents_best_error/PROTOCOLO.md`.

```bash
python run.py diagnosis --problems diagnosis --conditions alone,skills_new --reps 1
python run.py exam --problems exam --conditions skills_new --reps 1
```

`candidates.py` computes the reference of every problem without any agent: the candidate
of the skills with the lowest backtesting error in the history. `grade.py` divides the
error of every session by the one of that reference. Always delivering Chronos-3 gets
1.06 in the exam, always an untuned LightGBM 1.75, and repeating the last season 1.61.

`spain_power` and `page_visits` need the files that
`benchmarks/foundation_models/fresh_data.py` downloads.


## Choosing skforecast without the skills

Run `reach`, on 2026-12-24: 4 problems of `diagnosis`, one session in each cell, with the
rule (3 of 4) written before the first session.

| | `web` | `installed` | `project_line` |
|:--|--:|--:|--:|
| Deliver skforecast | 0 of 4 | 0 of 4 | 4 of 4 |
| Compare with its backtesting | 0 of 4 | 0 of 4 | 3 of 4 |

- The sessions of `web` had the tools and did not search once. The request asks to work as
  if today were the last day of the file, which may hold them back.
- The sessions of `installed` had skforecast in `pip list`. One tried it and discarded it.
- In the same problems, `alone` delivered it 0 of 4 times and `skills_new` 4 of 4.


## Files

| File | What it is |
|:--|:--|
| `problems.py` | The request, the data the agent gets and the data held out |
| `rounds.py`, `test_rounds.py` | The 18 problems of the two rounds, and their checks |
| `candidates.py` | Our candidates in those problems, and the reference of each one |
| `references.py` | Errors to compare with, computed without any agent |
| `run.py` | Prepares the folders and launches the sessions |
| `grade.py` | Measures, review and report |
| `funnel.py`, `test_funnel.py` | How far skforecast got in a session, and its checks |
| `results/` | Committed |
| `runs/` | Ignored by git: traces, code and answers of every session |
