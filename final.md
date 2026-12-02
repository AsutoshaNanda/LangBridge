# Final summary: LangBridge

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebooks and the saved C++ files in this repo.

## 1. Summary

- **What it does:** Language models rewrite slow Python code as fast C++ code. The app compiles the C++, runs both versions, and shows the results and the run times.
- **Models:** GPT-5, Claude Sonnet 4 and Gemini 2.5 Pro, plus 4 open code models (CodeQwen 1.5 7B, CodeLlama 70B, StarCoder2 15B, CodeGemma 7B) on Hugging Face endpoints.
- **Best result:** A Python test took 14.94 s. The C++ from GPT-5 gave the same answer in 0.0018 s.
- **App:** A Gradio page: paste Python, pick a model, convert, run both.

## 2. Final algorithm and model

- **Method:** Prompting, no training. The system prompt asks for C++ that gives identical output in the fastest time on an Apple M-series Mac.
- **Compile:** `clang++ -O3 -std=c++17` (later `-Ofast` with Apple M1 tuning).
- **Check:** Run the Python and the C++. Compare the printed result and the run time.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A Python program and a model choice. |
| **Output 1** | A C++ program. |
| **Output 2** | The printed result and run time of the Python and the C++ versions. |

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

## 6. What I tried

| Test | Python | GPT-5 C++ | Claude Sonnet 4 C++ | What it taught me |
|---|---|---|---|---|
| Calculate pi with a long series | 5.41 s, 3.141592658589 | 0.132 s, same digits | 0.092 s, different last digits (3.141592662604) | Faster is not enough. The output must match. |
| "Hard" test: maximum subarray sum, 20 runs of 10,000 random numbers | 14.94 s, 10980 | **0.0018 s**, 10980 | 0.487 s, 10980 | GPT-5 also changed the algorithm: it replaced the double loop with Kadane's 1-pass method ([optimized_practice03_hard_gpt.cpp](optimized_practice03_hard_gpt.cpp)). |
| Open models (CodeQwen, CodeLlama, StarCoder2, CodeGemma) | - | - | - | They ran on paid Hugging Face endpoints. Run times are not saved in the repo. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| The model added Markdown fences around the code. | Strip the fences before I save the file. |
| Claude's pi result did not match Python in the last digits. | Compare the printed output, not only the speed. |
| Large numbers can overflow in C++. | The prompt warns the model to support large number sizes. |
| The compiler flags must match the Mac chip. | Use flags for Apple ARM (`-march=armv8.3-a`, later `-mcpu=apple-m1`). |

## 8. My own contribution

All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Best speed-up (hard test, GPT-5) | About 8,000 times faster (14.94 s to 0.0018 s), same output | [LangBridge(Open Source + Frontier).ipynb](LangBridge%28Open%20Source%20%2B%20Frontier%29.ipynb) |
| Pi test speed-up (GPT-5) | About 41 times faster (5.41 s to 0.132 s), same output | Same notebook |
| Hardware | Apple M-series Mac | Same notebook |

## 10. Lessons learned

- Always check that the new code gives the same output.
- A good model can change the algorithm, not only translate it.
- Measure the run time on the same machine for both versions.
- Open models need paid endpoints or a big GPU for 7B to 70B sizes.
