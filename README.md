# Teaching an LLM to Reason — Letter Counting with GRPO

Large language models can write poetry and pass medical exams, yet they reliably fail a task a child can do: counting the letters in a word. This is a side effect of how they tokenize text — they don't "see" individual characters the way we do.

This project teaches a small open-source model to **reason step by step** and answer questions like *"How many g's are there in the word 'engage'?"* — first with prompting, then, when that proved unreliable, with reinforcement learning.

## Approach

1. **Chain-of-thought prompting.** Engineered a system prompt that breaks the task into steps (spell the word, number each letter, count the target). Result: better, but inconsistent.
2. **Reinforcement learning with GRPO.** Trained the model with Group Relative Policy Optimization and a set of custom **reward functions** that reward each correct step:
   - spelling the word correctly,
   - numbering the letters,
   - counting the target letter,
   - returning the answer in the required format,
   - and the final answer being correct.
3. **Evaluation.** Compared the base model vs. the trained model on the letter-counting task, and verified the trained model did not forget basic facts from its original training.

## Stack
- **Model:** Qwen 2.5 3B Instruct (open-source, 3B parameters)
- **Training:** GRPO via `unsloth` + `vllm` + TRL
- **Hardware:** single GPU (~15 GB VRAM, NVIDIA Tesla T4)
- **Data:** a letter-counting dataset built with HuggingFace `datasets`

## Key takeaway
The differentiator is rarely the model — it's the **training signal and the data**. The same model, trained with the right reward signal, starts succeeding where it used to fail.

## Run it
The notebook (`teaching_an_llm_to_reason.ipynb`) is GPU-dependent and was executed end-to-end on a Tesla T4. Open it in a GPU environment (Colab, Vocareum, or local CUDA) and run top to bottom.

---

*Completed as the capstone of the Udacity Generative AI Fundamentals nanodegree (ND608). Project 1 of a series of AI/agent projects.*
