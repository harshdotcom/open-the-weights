---
title: Your questions, answered first
lead: "The short answers, each with the lesson that shows why it is so. Read them now, and again at the end of the course."
---
## How they work

**How does a large language model work?** It is a file of numbers and a short program. The program cuts your text into tokens, turns each token into a list of numbers, lets the tokens look at each other in block after block, and ends with a probability for every possible next token. One is chosen, added to the text, and the program runs again. Start with [One job, done many times](@next-token) and finish [part 2](@whole-model) with a complete model that you wrote.

**What happens when it answers?** First it reads your whole question at once. Then it writes token by token, and for each token it has to fetch its weights from memory. So memory speed decides how fast one answer can be written, and serving many people in one batch decides what it costs. See [Read once, then write](@two-phases) and [The speed limit of writing](@speed-limit).

## Changing a model

**How can we change the weights?** They are numbers in a file, so you can open it and change them by hand. To make the model better, you let training do it: show an example, measure how wrong the guess was, and move every weight a tiny step in the direction that lowers the mistake. See [Move one weight and watch](@one-weight) and [Every way to change a weight](@ways-to-change).

**How do we fine-tune a model?** Take an open-weight model, prepare examples of the behaviour you want, keep some of them away as a test, and train a small addition called a LoRA on one GPU. Compare before and after on the test. Then merge the addition into the model and serve it. The recipes are [for a small model](@tune-small) and [for a large one](@tune-large).

**What data do we need?** Pairs of a question and the answer you wish for, in the same form in which people will really ask. Begin with 50 to 100 good, different examples and a separate test. Double them and see whether the score still rises. Clean and varied beats many. See [Six shapes of training data](@data-kinds) and [How many examples are enough](@data-how-much).

**Can we do this with any model?** Only if you can download its weights. With a closed model you use what its maker offers. See [Open-weight is not open source](@open-or-not): an **open-weight** model gives you the numbers, an **open source** one also gives you the code and tells you what data it learned from. Fine-tuning needs only the weights and a [licence](@licences) that allows it.

## Small and large

**How do we find a small or a large model?** Write down the job, the licence you need and the memory you have. Filter on Hugging Face by size and licence, take two or three from their makers' own pages, and let them answer twenty questions of your own, the smallest model first. The first one that is good enough is your model. See [How to find the right model](@choose-model), [small models](@small-models) and [large models](@large-models).

**How do we deploy a small model?** On a laptop with llama.cpp, Ollama or LM Studio. For real users, on one GPU with a server such as vLLM, which puts it behind a web address. See [A real model on your laptop](@laptop) and [One GPU, many users](@one-gpu).

**How do we deploy a big one?** Cut it over several GPUs in one server. If that is not enough, over several servers with a very fast network. For most people an API for the same open model is cheaper, and the course does that sum honestly. See [One model on eight GPUs](@big-one-server) and [the plan for 500 people](@project-big).

## GPUs

**Which types are there?** Cards for a desk (RTX 5090, RTX PRO 6000), single cards for a server (L4, L40S), boards with 8 GPUs (H100, H200, B200, B300), and whole racks (GB300, Vera Rubin). AMD has the Instinct line. Google and Amazon rent out their own chips. Look first at **memory**, to know what fits, then at **memory speed**, to know how fast it writes. See [the sum](@will-it-fit), [From the job to the GPU](@which-gpu) and the [table of all of them](@gpu-table).

**How do we use a GPU well?** Measure first, because "100% busy" does not mean what it says. Then stop the waiting, fill the batches, use fast kernels, and use fewer bits. See [Get more out of the same GPU](@go-faster).

**Which providers are there?** Seven kinds: big clouds, GPU clouds, marketplaces, serverless, model APIs, managed fine-tuning and free notebooks. For one H100, the price lists we read on 31 December 2026 run from under $3 to more than $11 an hour. See [Seven kinds of GPU provider](@provider-types), [prices](@provider-prices) and [India](@providers-india).
