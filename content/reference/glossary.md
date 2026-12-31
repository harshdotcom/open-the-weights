---
title: Every word in plain words
lead: "124 words of this field, each in a sentence or two. Press a word to open the lesson that explains it."
---
The words are in the order of the alphabet. The search at the top of the page also finds them inside the lessons.

## A and B

- **[Active weights](@experts)**: The weights that really work for one token. In a model with experts this is a small part of all weights.
- **[Adam, AdamW](@optimiser)**: The usual rule for moving weights in training. It keeps two extra numbers for each weight and gives every weight its own step size.
- **[Adapter](@lora-run)**: A small file of extra weights, mostly made with LoRA, that changes how a large model behaves.
- **[Alignment](@preference)**: Training that makes a model act as people want: helpful, honest and careful.
- **[Alpha](@tuning-settings)**: A LoRA setting. The added part is multiplied by alpha divided by the rank.
- **[API](@api-rent-own)**: A way for one program to ask another. With a model API you send text and pay for each token.
- **[Attention](@attention-idea)**: The step in which each token looks at the tokens before it and collects what is useful.
- **[Autoscaling](@autoscale)**: Copies of a model start and stop automatically as the number of users changes.
- **[AWQ](@quant-formats)**: A way to store weights in 4 bits that protects the weights that matter most.
- **[Backpropagation](@backprop)**: The method that finds the slope of the loss for every weight, by going through the model backwards.
- **[Bandwidth](@read-spec)**: How many bytes can move in a second. The bandwidth of GPU memory decides how fast one answer is written.
- **[Base model](@life-of-a-model)**: A model that has only learned to continue text. It has not been taught to answer questions.
- **[Batch](@batching)**: A group of texts that go through the model together.
- **[BF16](@number-formats)**: A number format with 16 bits, or 2 bytes. It has the range of FP32 with less detail, and it is the normal format for training.
- **[Block](@whole-model)**: One layer of a transformer: attention, then a feed-forward layer. A model is a stack of such blocks.
- **[BPE](@build-bpe)**: Byte pair encoding: it builds a vocabulary by joining the most frequent pair of pieces again and again.

## C and D

- **[Causal mask](@causal-mask)**: The rule that a token may not look at the tokens after it.
- **[Chat template](@data-format)**: The exact way a conversation is written as one text, with special tokens around each turn.
- **[Checkpoint](@train-minnow)**: A copy of the weights saved during training, so that you can go back or go on.
- **[Cold start](@serverless)**: The wait while a sleeping copy of a model wakes up and loads its weights.
- **[Contamination](@leaderboards)**: When questions of a test were in the training text. The score then looks better than the model is.
- **[Context length](@long-context)**: The most tokens that a model can handle at once, question and answer together.
- **[Continuous batching](@continuous-batching)**: Giving a free place in the batch to the next request at once, instead of waiting for the whole group.
- **[Cross-entropy](@loss)**: The usual loss of a language model: how surprised it was by the right next token.
- **[CUDA](@why-gpu)**: NVIDIA's software for running programs on its GPUs.
- **[Decode](@two-phases)**: The writing phase of an answer, one token after another. Memory speed is its limit.
- **[Deduplication](@data-clean)**: Taking out texts that appear more than once.
- **[Dense model](@experts)**: A model in which every weight works for every token.
- **[Distillation](@distil)**: Training a small model to copy the answers, or the probabilities, of a larger one.
- **[Dot product](@vectors)**: Multiply two lists pair by pair and add the results. Above zero, the lists point in a similar direction. Below zero, in opposite ones.
- **[DPO](@preference)**: Training on pairs of answers, one better and one worse, so that the better kind becomes more likely.

## E to G

- **[Embedding](@embeddings)**: The list of numbers that stands for a token inside the model.
- **[Epoch](@tuning-settings)**: One pass through all the training examples.
- **[Expert parallelism](@big-many-servers)**: Placing different experts of one model on different GPUs.
- **[Feed-forward layer](@feed-forward)**: The part of a block that works on each token alone. Most weights of a model are here.
- **[Fine-tuning](@ways-to-change)**: Training a finished model a little more, on your own examples.
- **[FLOP](@training-bill)**: One sum with decimal numbers. FLOPS with an S at the end means sums per second.
- **[FP8, FP4](@number-formats)**: Number formats with 8 and 4 bits. They make a model smaller and faster and a little less exact.
- **[FSDP](@many-gpu-training)**: A way to train with weights, slopes and optimiser numbers cut up over many GPUs.
- **[GGUF](@make-gguf)**: The one-file model format of llama.cpp and the programs built on it.
- **[GPTQ](@quant-formats)**: A way to store weights in few bits that corrects the rounding errors as it goes.
- **[GPU](@why-gpu)**: A chip with thousands of simple workers that do the same sum on many numbers at once.
- **[Gradient](@one-weight)**: The slope of the loss for each weight. It says which way to move the weight.
- **[Gradient accumulation](@save-memory)**: Adding up the slopes of several small batches before one step, when a large batch does not fit.
- **[Greedy decoding](@sampling)**: Always taking the token with the highest probability.
- **[Grouped-query attention](@shared-heads)**: Several query heads share one set of keys and values, which makes the cache smaller.
- **[GRPO](@rewards)**: A training method that lets the model write several answers and makes the better ones more likely.

## H to K

- **[Hallucination](@next-token)**: A statement that sounds right and is not true.
- **[HBM](@inside-gpu)**: The very fast memory that sits beside the chip on large data centre GPUs.
- **[Head](@many-heads)**: One of several small attentions that work side by side in a block.
- **[Inference](@two-phases)**: Using a trained model to get answers. The weights do not change.
- **[InfiniBand](@links)**: A fast network between servers. Its speed is given in bits, not bytes.
- **[Instruct model](@life-of-a-model)**: A model that was trained further to follow instructions and to answer.
- **[INT8](@fewer-bits)**: Whole numbers with 8 bits, used to store or calculate with weights.
- **[Kernel](@inside-gpu)**: A small program that runs on the GPU, such as one matrix product.
- **[KV cache](@kv-cache)**: The stored keys and values of all tokens read so far, so that no token is read twice.

## L and M

- **[Latency](@latency-words)**: How long one user waits.
- **[Layer](@whole-model)**: One step of the model. People often use the word for a whole block.
- **[Learning rate](@learning-rate)**: How far each weight moves in one training step.
- **[Licence](@licences)**: The text that says what you may do with a model or a program.
- **[llama.cpp](@laptop)**: A program that runs language models on ordinary computers, with or without a GPU.
- **[Logits](@softmax)**: The raw scores for each possible next token, before they become probabilities.
- **[LoRA](@lora-idea)**: Fine-tuning that keeps the old weights as they are and trains two thin tables beside them.
- **[Loss](@loss)**: One number for how wrong the guesses were. Training makes it smaller.
- **[Loss mask](@data-format)**: Marks the tokens that the model should not learn from, such as the user's question.
- **[Matrix](@matrices)**: A table of numbers. Most work in a model is multiplying a table by a list.
- **[Merging](@merge-export)**: Adding a LoRA adapter into the weights, so that one ordinary model remains.
- **[MIG](@share-gpu)**: A way to cut one GPU into up to seven separate parts, each with its own memory.
- **[Mixed precision](@number-formats)**: Training with 16-bit sums while the exact copy of the weights stays in 32 bits.
- **[Mixture of experts](@experts)**: A model with many feed-forward parts, of which only a few work for each token.
- **[MLA](@shared-heads)**: Multi-head latent attention: keys and values are kept in a short, packed form.
- **[Model card](@read-card)**: The page of a model that says what it is, how it was made and what it may be used for.
- **[Multi-head attention](@many-heads)**: Attention done several times side by side, with smaller lists.

## N to P

- **[NF4](@qlora)**: The 4-bit format used by QLoRA. Its steps are closer together near zero, where most weights are.
- **[NVLink](@links)**: NVIDIA's fast link between GPUs, several times faster than the ordinary slot in a computer.
- **[On-demand](@provider-prices)**: A rented machine at the normal price that you can stop at any time.
- **[Open source AI](@open-or-not)**: A model that anyone may use, study, change and share, published with its weights, its code and a full description of its data.
- **[Open-weight model](@open-or-not)**: A model whose weights you can download. Its data and training code may stay secret.
- **[Optimiser](@optimiser)**: The rule that turns slopes into changes of the weights.
- **[Overfitting](@overfitting)**: Learning the training examples by heart and doing worse on new ones.
- **[PagedAttention](@paged-cache)**: Storing the cache in small blocks, so that little memory is wasted.
- **[Parameter](@weights-file)**: Another word for a weight, one learned number of the model.
- **[Perplexity](@loss)**: A friendlier form of the loss: between how many choices the model seems to waver.
- **[Pipeline parallelism](@big-many-servers)**: Placing the first blocks of a model on one machine and the next blocks on another.
- **[Prefill](@two-phases)**: The reading phase, in which the whole prompt goes through the model at once.
- **[Prefix cache](@paged-cache)**: Keeping the cache of a beginning that many requests share, such as the same instructions.
- **[Pretraining](@life-of-a-model)**: The first and longest training, on a very large amount of text.
- **[Prompt](@token-traps)**: The text that you give to the model.
- **[Prompt injection](@safe-serving)**: Text that hides an instruction, so that the model obeys it instead of its owner.

## Q and R

- **[QLoRA](@qlora)**: LoRA on a model whose frozen weights are stored in 4 bits.
- **[Quantisation](@fewer-bits)**: Storing weights with fewer bits. The file gets smaller and the numbers less exact.
- **[Query, key, value](@queries-keys)**: The three lists that each token makes for attention: what it looks for, what it offers, and what it gives.
- **[RAG](@need-tuning)**: Retrieval: a program first finds fitting texts and puts them into the prompt.
- **[Rank](@lora-idea)**: The width of the two thin LoRA tables. A higher rank can learn more and costs more memory.
- **[Residual stream](@norm-residual)**: The path through the model that each block only adds to.
- **[Reward](@rewards)**: A score that says how good an answer was, used to train without a model answer.
- **[RMSNorm](@norm-residual)**: A step that keeps lists of numbers at a steady size.
- **[ROCm](@amd-gpus)**: AMD's software for running programs on its GPUs.
- **[RoPE](@positions)**: Rotary position embedding: it turns pairs of numbers by an angle that depends on the place in the text.

## S

- **[Safetensors](@file-formats)**: A file format for weights that holds only numbers and cannot run code.
- **[Sampling](@sampling)**: Choosing the next token by chance, following the probabilities.
- **[Scaling laws](@scaling-laws)**: Rules that say how the loss falls with more weights, more text and more computing.
- **[SFT](@full-tuning)**: Supervised fine-tuning: training on examples of a question and its good answer.
- **[Softmax](@softmax)**: The sum that turns scores into probabilities that add up to 1.
- **[Special token](@token-traps)**: A token with a job of its own, such as the end of a text or the start of a turn.
- **[Speculative decoding](@speculative)**: A small model guesses some tokens ahead, and the large one checks them all in one run.
- **[Spot](@provider-prices)**: A cheap rented machine that the provider may take back at any time.

## T

- **[Temperature](@sampling)**: A setting for chance. Low makes the likely tokens still more likely, high makes the choices more equal.
- **[Tensor](@vectors)**: A block of numbers with any number of directions: a list, a table, a stack of tables.
- **[Tensor parallelism](@big-one-server)**: Cutting each table of the model into parts, so that several GPUs work on the same block.
- **[Thinking model](@thinking-models)**: A model that writes out its steps before the answer. You wait and pay for those tokens too.
- **[Throughput](@latency-words)**: How many tokens or requests the whole system finishes in a second.
- **[Time to first token](@latency-words)**: The wait between sending a prompt and seeing the first piece of the answer.
- **[Token](@tokens)**: A piece of text that the model treats as one unit, often a short word or a part of a word.
- **[Top-k, top-p](@sampling)**: Rules that drop unlikely tokens before the choice: keep the best k, or keep the best until they add up to p.
- **[TPU](@other-chips)**: Google's own chip for AI. You rent it in Google's cloud.
- **[Transformer](@whole-model)**: The design of nearly all language models: blocks of attention and feed-forward layers.

## V to Z

- **[Validation set](@overfitting)**: Examples kept out of training, to see whether the model learned more than the examples themselves.
- **[Vector](@vectors)**: A list of numbers.
- **[vLLM](@one-gpu)**: A widely used program that serves language models on GPUs to many users.
- **[Vocabulary](@tokens)**: All the tokens that a model knows, each with its number.
- **[VRAM](@will-it-fit)**: The memory of a GPU. Weights, cache and working room must fit in it.
- **[Weight](@weights-file)**: One learned number of the model. Changing weights is what training does.
- **[Zero-shot, few-shot](@need-tuning)**: Asking without any example, or with a few examples in the prompt.
