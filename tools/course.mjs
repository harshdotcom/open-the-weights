// The order of the course. Every lesson may only use ideas from lessons above it.
import { existsSync } from 'node:fs';
export const site = { title: 'Open the Weights', sub: 'How language models work inside, and how to change, run and pay for one', prefix: 'otw' };
export const parts = [
  { id: 'start', dir: '0-start', title: 'Before you start', blurb: '', lessons: ['answers', 'how-to-learn', 'setup', 'roadmap'] },
  { id: 'numbers', dir: '1-numbers', n: 1, title: 'From text to numbers and back', blurb: 'A language model is a file of numbers that guesses the next piece of text. You open such a file, cut text into pieces, and turn scores into words.',
    groups: [['One job: guess what comes next', ['next-token', 'count-model', 'weights-file']],
      ['The only maths you need', ['vectors', 'matrices']],
      ['Text goes in', ['tokens', 'build-bpe', 'token-traps', 'embeddings']],
      ['Text comes out', ['softmax', 'sampling', 'first-model']]] },
  { id: 'inside', dir: '2-inside', n: 2, title: 'Inside the transformer', blurb: 'Attention, the feed-forward layer and the path between them, first by hand, then in code, until you have written the whole model yourself.',
    groups: [['Attention, step by step', ['attention-idea', 'queries-keys', 'causal-mask', 'many-heads', 'positions', 'shared-heads']],
      ['The rest of a block', ['feed-forward', 'norm-residual', 'whole-model']],
      ['Read any model', ['count-weights', 'experts', 'other-shapes', 'read-config', 'look-inside']]] },
  { id: 'training', dir: '3-training', n: 3, title: 'How the weights change', blurb: 'Training moves every number a tiny step towards fewer wrong guesses. You move one weight by hand, then train a whole model on your own computer.',
    groups: [['One step of learning', ['loss', 'one-weight', 'backprop', 'optimiser', 'learning-rate']],
      ['A whole training run', ['train-minnow', 'overfitting', 'training-data', 'number-formats']],
      ['When the model is huge', ['scaling-laws', 'many-gpu-training', 'training-bill', 'life-of-a-model']]] },
  { id: 'open', dir: '4-open', n: 4, title: 'Find an open model', blurb: 'What open-weight and open source really mean, what each licence allows, and how to choose a small or a large model for a real job.',
    groups: [['What open means', ['open-or-not', 'licences']],
      ['The models of today', ['model-map', 'small-models', 'large-models']],
      ['Choose with care', ['read-card', 'file-formats', 'leaderboards', 'own-test', 'choose-model', 'first-download']]] },
  { id: 'tune', dir: '5-tune', n: 5, title: 'Fine-tune it', blurb: 'All the ways to change the weights of a model someone else trained: the data you need, full training, LoRA, preferences, rewards, and how to prove it got better.',
    groups: [['Before you train', ['need-tuning', 'ways-to-change', 'edit-by-hand']],
      ['The data you need', ['data-kinds', 'data-format', 'data-how-much', 'data-clean', 'data-make']],
      ['Change the weights', ['full-tuning', 'lora-idea', 'lora-run', 'qlora', 'tuning-settings', 'read-curves', 'forgetting']],
      ['Beyond examples', ['preference', 'rewards', 'new-knowledge', 'distil']],
      ['Finish the job', ['judge-tuning', 'merge-export', 'tune-small', 'tune-large', 'tuning-risks', 'project-tune']]] },
  { id: 'inference', dir: '6-inference', n: 6, title: 'How inference works', blurb: 'What happens between your question and the answer, why memory speed decides almost everything, and each trick that makes a model answer faster and cheaper.',
    groups: [['One answer', ['two-phases', 'kv-cache', 'cache-size', 'speed-limit', 'latency-words']],
      ['Many people at once', ['batching', 'continuous-batching', 'paged-cache']],
      ['Smaller and faster', ['fewer-bits', 'quant-formats', 'speculative', 'fast-kernels']],
      ['Shape the answer', ['force-format', 'thinking-models', 'long-context', 'project-engine']]] },
  { id: 'gpus', dir: '7-gpus', n: 7, title: 'GPUs: choose, measure, rent', blurb: 'What a GPU is made of, how to read its data sheet, every type you can buy or rent, how to use all of it, and what it costs.',
    groups: [['What a GPU is', ['why-gpu', 'inside-gpu', 'read-spec', 'links']],
      ['The types', ['nvidia-gpus', 'desk-gpus', 'amd-gpus', 'other-chips', 'will-it-fit', 'which-gpu']],
      ['Use all of it', ['gpu-util', 'find-bottleneck', 'save-memory', 'go-faster', 'share-gpu']],
      ['The providers', ['provider-types', 'provider-prices', 'providers-india', 'rent-first-gpu', 'gpu-bill']]] },
  { id: 'deploy', dir: '8-deploy', n: 8, title: 'Deploy small, deploy big', blurb: 'From a model on your laptop to one spread over many machines: serve it, test it under load, keep it safe, and change it without breaking anything.',
    groups: [['Decide and begin', ['api-rent-own', 'model-server', 'laptop', 'make-gguf', 'phone-browser']],
      ['One GPU, real users', ['one-gpu', 'container', 'serve-adapters', 'serverless']],
      ['Big models', ['big-one-server', 'big-many-servers', 'split-serving']],
      ['Keep it running', ['autoscale', 'load-test', 'watch', 'safe-serving', 'update-safely']],
      ['Put it together', ['project-small', 'project-big', 'next-steps']]] },
];
for (const p of parts) if (p.groups) p.lessons = p.groups.flatMap(g => g[1]);
// pages outside the lessons; the last ones are made by the build
export const refs = [['lab', 'Play with Minnow'], ['calculators', 'Calculators'], ['gpu-table', 'GPU table'], ['provider-table', 'Provider table'], ['model-table', 'Model table'], ['one-page', 'Sums on one page'], ['glossary', 'Glossary'], ['review', 'Review questions'], ['sources', 'Sources']];
const at = p => new URL('../content/' + p, import.meta.url).pathname;
export function lessonFiles() {
  const out = [];
  for (const p of parts) p.lessons.forEach((id, i) => { const path = at(`${p.dir}/${id}.md`); if (existsSync(path)) out.push({ id, path, part: p, n: i + 1 }); });
  for (const id of ['lab', 'calculators', 'gpu-table', 'provider-table', 'model-table', 'one-page', 'glossary']) if (existsSync(at(`reference/${id}.md`))) out.push({ id, path: at(`reference/${id}.md`), part: null });
  return out;
}
