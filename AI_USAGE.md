# AI use log

Every prompt to a coding agent or a chatbot about this project goes here. Asking for explanations, pointers to documentation or a hint is allowed; letting an agent write the solution is not.

- Log each prompt when you send it, as one row: the date, the tool or model, the prompt as written, and what you took from the answer.
- A short prompt goes into the table as written. For a long prompt, or one with a line break or a `|`, write "see P1" (P2, P3, ...) in the prompt column and paste the prompt word for word under [Long prompts](#long-prompts).
- Never paste keys, access tokens (such as a Hugging Face token), passwords or personal data. Replace them with `<removed>`.

| Date | Tool or model | Prompt, as written | What we took from the answer |
|---|---|---|---|
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “so now i will do this projects, but i do not know how to begin, please guide me to do it” | We confirmed the repository is clean, checked the required tools, and chose the echo baseline as the first step before provider setup. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “so now let begin step by step, explain to me what i am doing , and why and also guide me to implement this. now should implent these py module ?” | We mapped the existing comparison modules and identified store, download, and echo generation as the first implementation slice; we will not implement the controller or provider client yet. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “how to add the stpre.py in backend ?” | We added the first persistent HumanEval store module and unit tests for reuse and interruption safety. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “please creat this file” | We created the HumanEval+ dataset loader and tests for valid and malformed task records. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “and then please go on” | We added the humaneval terminal commands, verified and downloaded the pinned dataset, and generated 164 echo answers. A second run reused all 164 and generated zero new answers. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “1. Import the shared GPT-4 run. here need to installl or just use the gpt4 api is enough? and here why isolate python runner ? here is already the uv , we have the python env , right?” | We confirmed the shared GPT-4 answers should be downloaded/imported, not generated with an API, and the runner needs a separate interpreter/environment. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “here what is the echo answers? it is the pervious generated answer by gpt4 ? and here SHA256 why we need it ? to connect with gpt4 ? still not quite understand what does the echo do ?” | We clarified that echo answers come from canonical reference solutions, not GPT-4, and that SHA-256 verifies downloaded data and ties stored runs to an exact dataset. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “so now let us continue” | We set up the separate runner environment, inspected the base/plus fields, implemented isolated grading, and verified echo base 164/164 and echo plus 163/163. HumanEval/32 is excluded from plus because its extended test incorrectly expects a tuple-unpackable result from the canonical scalar root. |
| 2026-12-03 | GitHub Copilot (MAI Code 2 Flash) | “please continue” | We added and tested the pinned GPT-4 archive importer. It stores 164 answers, grades base as 145/164, matching published HumanEval counts, and grades plus as 133/163 with this runner. |
| 2026-12-10 | GitHub Copilot (MAI Code 2 Flash) | “last time where we were ? can we go to the next step?” | We reconstructed progress and began Step 3 by adding the NVIDIA Build provider adapter, a `generate nemotron` command, generation identity fields, and provider unit tests. |
| 2026-12-10 | GitHub Copilot (MAI Code 2 Flash) | “ok let move on” | We improved code-block extraction, supported both flat echo and exchange-format Nemotron records, regraded the 20-task Nemotron run, wired the real store-backed comparison controller, and defaulted the page to Nemotron versus GPT-4. |

## Long prompts

Each prompt sits between two lines of four backticks, so code blocks inside the prompt stay intact.

### P1

````text
The prompt, word for word.
````
`````
