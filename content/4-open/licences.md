---
title: What a licence lets you do
lead: "Before you build on a model, read one file. You learn which licences are free, which have a limit, and the five questions that find the limit."
docs: Apache License 2.0 | https://www.apache.org/licenses/LICENSE-2.0; MIT License | https://opensource.org/license/mit; Llama 4 licence | https://dev.meta.ai/llama/llama4/license
---
::: strip
```fig h=280 alt="Three gates: free licences are open, conditional licences have a barrier with a size limit, research licences are closed for business."
[['free to use', 'Apache 2.0, MIT,\nOpenMDW', 'neg'], ['free up to a limit', 'Llama, Qwen-Max, Kimi,\nGLM-5.4, Mistral 5, LFM', 'hot'], ['not for business', 'Mistral Research,\nMiniMax without notice', 'pos']].forEach(([a, b, c], i) => {
  const y = 14 + i * 90; box(14, y, 332, 78, '', {}); path(`M14 ${y + 8}V${y + 70}`, {c, sw:6});
  t(34, y + 26, a, {a:'start', b:true, size:16, c}); t(34, y + 47, b, {a:'start', size:14, c:'soft'}); });
```
Most small and middle models stand at the top. More and more of the largest stand in the middle.

```fig h=280 alt="The yearly income at which you need a separate agreement: 10 million dollars for LFM, 20 for MiniMax, Kimi K3.1 and Muse Spark, 50 for Qwen3.8-Max, 1000 for GLM-5.4 and Mistral 5."
t(180, 24, 'when you have to ask first', {b:true}); t(180, 44, 'US$ in 12 months, longer bar = more freedom', {size:13, c:'soft'});
[['LFM', 10], ['MiniMax', 20], ['Kimi K3.1', 20], ['Muse Spark', 20], ['Qwen3.8-Max', 50], ['GLM-5.4', 1000], ['Mistral 5', 1000]].forEach(([n, v], i) => { const y = 60 + i * 30, w = Math.log10(v) / 3 * 150;
  t(108, y + 15, n, {a:'end', size:14}); box(118, y, w, 21, '', {fill:v < 100 ? 'hot' : 'neg', r:3}); t(126 + w, y + 15, v < 1000 ? v + 'M' : '1,000M', {a:'start', size:14, c:'soft'}); });
```
Each licence counts something different: the whole company, or only the service that sells the model. The scale is stretched so that the small ones stay visible.
:::

## Five questions

The licence is a text file called `LICENSE` in the model's own folder on Hugging Face. Open that file, not a blog post about it. You are looking for five answers:

1. **May I earn money with it?** Look for "commercial".
2. **Is there a size limit?** Look for "monthly active users", "revenue" and a number.
3. **May I sell the model itself as a service?** Look for "hosted", "API", "model as a service". This is stricter than using it inside your own product.
4. **May I share a fine-tuned version, and what must it be called?** Look for "derivative".
5. **May I train another model on its answers?** Look for "outputs" and "distillation". You will need this in [Small learns from large](@distil).

This page gives a summary in plain words of what the files said on 31 December 2026 (some opened as a copy from November or December). It is not legal advice. Makers change the licence from one version to the next, so check the exact version that you download.

## The free ones

**Apache 2.0** and **MIT** are old software licences, and they are short. You may use, change, sell and share. You must keep the licence text and the copyright notice. Apache also asks you to mark the files that you changed, and it gives you a right to use the maker's patents, which ends if you sue someone over patents in the same work.

**[OpenMDW 1.1](https://openmdw.ai/)** is a newer one, written for models. It covers weights, code and documents together, and lets you use them "without restriction".

| Licence | Models that use it |
|---|---|
| Apache 2.0 | Qwen3.5, Qwen3.8-27B and Qwen4-35B-A3B, [Gemma 4](https://ai.google.dev/gemma/docs/core/model_card_4), gpt-oss, Mistral Small 4, Muse Glimmer, Granite 4.2, OLMo 3, SmolLM3, Sarvam 30B and 105B |
| MIT | [DeepSeek V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE), Phi-4-mini, GLM-5 to 5.2, GLM-5.3-Flash |
| OpenMDW 1.1 | Nemotron 3 Ultra and 3.5 Lightning |

For a learner, and for most small companies, one of these three ends the search. Every size from 0.1B to more than 1,000B exists under them.

## The ones with conditions

| Licence | You may use it in business if | Also |
|---|---|---|
| [Llama 4](https://dev.meta.ai/llama/llama4/license) | you had at most 700 million users a month when Llama 4 came out | show "Built with Llama"; if you share a model trained with it, or with its answers, the name must begin with "Llama" |
| [Gemma terms](https://ai.google.dev/gemma/terms), **only Gemma 1 to 3n** | you follow Google's list of forbidden uses | a model trained on its answers to copy it stays under the same terms |
| [Qwen3.8-Max](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE) | under US$50M in 12 months, when you sell it as a service or as a work assistant | show the name if you are very large |
| [Qwen Community 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) | you use it inside your company, or in other products | selling it as a service or a work assistant needs an agreement **at any size** |
| [Kimi K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE) | under US$20M in 12 months from selling it as a service | show the name if you are very large |
| [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) | under US$20M in 12 months from selling it as a service | show "Built with Muse Spark Open"; read on the model's page only |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE) | nearly always | groups over US$1B that sell it as a service must pass a security review |
| [Mistral 5](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | your company earns under US$1B a year and does not sell it as a service | read on the model's page; the licence file did not open for us |
| [LFM](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) | your company earns under US$10M a year | above that: no business use |

## The ones to read twice

- **[Mistral Research Licence](https://mistral.ai/static/licenses/MRL-0.1.md)**: research only. Daily work in a company does not count as research. The answers of the model fall under it too.
- **[MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/LICENSE)**: free for non-commercial use. For business you must send a notice first, and over US$20M a year you need written permission.
- **[Krutrim](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct/blob/main/LICENSE.md)** (India): asks for a separate licence for cloud services and for selling changed versions.

::: idea Watch the largest models
In 2026 several makers moved their largest models from Apache or MIT-like licences to one of their own: Kimi from K2 to K3, GLM from 5.2 to 5.3, Mistral from Large 3 to Large 4. Small and middle models mostly stayed free. DeepSeek stayed on MIT.
:::

::: trap The licence of the parent
Someone fine-tunes a Llama model and uploads it with the label "Apache 2.0". The label does not change where it came from. The conditions of the original still travel with it. Always look up the base model, and read **its** licence too. How to find the parent is in [Read a model card](@read-card).
:::

::: exercise Three companies, three answers
Decide with the tables above. (a) Asha's shop, US$200,000 a year, wants a help bot on its own website, and likes Qwen3.8-Flash-Next (Qwen Community 1.0). (b) Ravi wants to sell access to the same model by the token. (c) Meera's company earns US$15M a year and wants LFM3 inside its app.
---
(a) A help bot in your own shop is not "selling the model as a service", so by our reading it is allowed. Because "AI work assistant" is a wide word, Asha should read that paragraph in the file, or take a model under Apache 2.0 and stop worrying. (b) Not without an agreement. This licence asks for one at any size. (c) No. LFM stops at US$10M of yearly revenue. Meera needs an agreement with the maker or another model.
:::

::: quiz A model has 400B weights and is under plain MIT. You are a company of 5,000 people and want to sell access to it. Allowed?
- [x] Yes, if you keep the copyright and licence notice
- [ ] No, large models always need an agreement
- [ ] Only for research
---
The licence decides, not the size of the model or of your company. MIT has no limit for users, income or kind of business.
:::

::: recap
- Open the `LICENSE` file of the exact version, and ask the five questions.
- Apache 2.0, MIT and OpenMDW: use, change, sell and share, if you keep the notices.
- Conditions mostly hit very large companies and people who sell the model as a service.
- A fine-tuned model carries the conditions of its parent.
:::
