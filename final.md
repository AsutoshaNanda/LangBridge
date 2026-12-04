# Final summary: LangBridge

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebooks and the saved C++ files in this repo.

## 1. Summary

- **What it does:** Language models rewrite slow Python code as fast C++ code. The app compiles the C++, runs both versions, and shows the results and the run times.
- **Models:** GPT-5, Claude Sonnet 4, and Gemini 2.5 Pro, plus 4 open code models (CodeQwen 1.5 7B, CodeLlama 70B, StarCoder2 15B, CodeGemma 7B) on Hugging Face endpoints.
- **Best result:** A Python test took 14.94 s. The C++ from GPT-5 gave the same answer in 0.0018 s.
- **App:** A Gradio page: paste Python, pick a model, convert, run both.

## Words used in this file

| Word | Meaning |
|---|---|
| **C++** | A programming language that runs much faster than Python, because a compiler turns it into machine code first. |
| **Compiler (clang++)** | The program that turns C++ text into a program that the computer can run. |
| **Optimization flags** | Compiler settings such as `-O3` that make the program faster. |
| **Maximum subarray sum** | A classic task: find the run of numbers in a list with the biggest total. |
| **Kadane's method** | A fast way to solve that task in 1 pass over the list. |
| **LCG** | A simple random-number formula. With the same seed, it always gives the same numbers. |

## 2. Final algorithm and model

- **Method:** Prompting, no training. The system prompt asks for C++ that gives identical output in the fastest time on an Apple M-series Mac. It also asks the model to keep the random-number formula identical, so that the results can match.
- **Compile:** `clang++ -O3 -std=c++17` (later `-Ofast` with Apple M1 tuning).
- **Check:** Run the Python and the C++. Compare the printed result and the run time.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A Python program and a model choice. |
| **Output 1** | A C++ program. |
| **Output 2** | The printed result and the run time of the Python and the C++ versions. |

**1 real example (the "hard" test).**

- **Input:** A Python program that makes 20 lists of 10,000 random numbers from -10 to 10 (LCG, seed 42), finds the maximum subarray sum of each list with a double loop, and prints the total.
- **Output (GPT-5):** A C++ program that uses Kadane's method ([optimized_practice03_hard_gpt.cpp](optimized_practice03_hard_gpt.cpp)).
- **Result:** Python printed 10980 in 14.94 s. The C++ printed 10980 in 0.0018 s.

## 4. Libraries and frameworks

- Python, OpenAI SDK, Anthropic SDK, Google Gemini SDK
- Hugging Face Hub and Transformers (open models through inference endpoints)
- clang++ (C++ compiler), subprocess (compile and run)
- Gradio (web page)

## 5. Pipeline

1. Send the Python code with the system prompt to the chosen model.
2. Stream the C++ answer and remove the Markdown fences.
3. Save it as `optimized.cpp`.
4. Compile it with clang++ and optimization flags.
5. Run the Python and the C++ programs.
6. Show both results and both run times.

## 6. How I checked the output

- **Same output:** The C++ must print the same result as the Python. A fixed seed (42) and an identical random-number formula make this check possible.
- **Same machine:** Both versions run on the same Mac.
- **Error found:** Claude's pi program printed different last digits (3.141592662604 vs 3.141592658589). So "faster" alone is not a pass.
- **Weak point:** Each time comes from 1 run with `time.time()`. There are no repeated runs, so small times (for example 0.0018 s) carry a lot of noise.
- **Not measured:** The open models' run times are not saved.

## 7. What I tried

| Test | What it is | Python | GPT-5 C++ | Claude Sonnet 4 C++ | What I learned |
|---|---|---|---|---|---|
| Pi | Calculate pi with a long series | 5.41 s, 3.141592658589 | 0.132 s, same digits | 0.092 s, different last digits | Faster is not enough. The output must match. |
| Hard test | Maximum subarray sum, 20 lists of 10,000 numbers | 14.94 s, 10980 | **0.0018 s**, 10980 | 0.487 s, 10980 | GPT-5 also changed the algorithm (Kadane's method), not only the language. |
| Open models | CodeQwen, CodeLlama, StarCoder2, CodeGemma on paid endpoints | - | - | - | They ran, but their times are not saved. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The model added Markdown fences around the code. | Strip the fences before I save the file. |
| Claude's pi result did not match Python in the last digits. | Compare the printed output, not only the speed. |
| Large numbers can overflow in C++. | The prompt tells the model to support large number sizes. |
| The compiler flags must match the Mac chip. | Use flags for Apple ARM (`-march=armv8.3-a`, later `-mcpu=apple-m1`). |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Test inputs | Fixed by seed 42 and the LCG formula, so the Python result is always 10980. |
| Generated code | The C++ files from GPT and Claude are saved in the repo. |
| Models | No temperature is set, so a new run can give different C++ code. |
| Library versions | Not fixed. There is no `requirements.txt` file. |
| Hardware | The times are for an Apple M-series Mac. Other machines give other times. |
| How to run | Put the API keys in a `.env` file and run [LangBridge.ipynb](LangBridge.ipynb). `clang++` must be installed. |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Best speed-up (hard test, GPT-5) | About 8,000 times faster (14.94 s to 0.0018 s), same output | [LangBridge(Open Source + Frontier).ipynb](LangBridge%28Open%20Source%20%2B%20Frontier%29.ipynb) |
| Pi test speed-up (GPT-5) | About 41 times faster (5.41 s to 0.132 s), same output | Same notebook |

## 11. Lessons learned

- Always check that the new code gives the same output.
- A good model can change the algorithm, not only translate it.
- Measure the run time on the same machine for both versions, and repeat each run several times.
- Open models need paid endpoints or a big GPU for 7B to 70B sizes.
