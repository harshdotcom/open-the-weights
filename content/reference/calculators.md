---
title: Three sums before you pay
lead: "Will the model fit, what does a million tokens cost on a GPU, and when is your own GPU cheaper than an API? Change the numbers and see."
---
All three calculators work in your browser. They keep your numbers on this device and send nothing. They give a first estimate, so test before you spend real money.

## Does it fit?

Choose a model and a GPU. The bar shows the weights, the cache of all people and some working room, and the line marks the memory that you have.

::: widget fit
Choose Qwen3-8B with 4.5 bits, and one RTX 4090. Then raise the number of people from 1. With 4 people the cache is larger than the weights, and with 16 it no longer fits.
:::

The sizes of the models come from their own files, and the memory and speed of the GPUs from the [GPU table](@gpu-table). For a model that is not in the list, change the three numbers under its name. The lessons behind this sum are [How large the cache gets](@cache-size), [the speed limit](@speed-limit) and [Will it fit](@will-it-fit).

## What does a million tokens cost?

You rent a GPU by the hour, whether it works or not. So the price of a token depends on how fast the GPU writes, and on how much of the day it is busy.

::: widget gpu-bill
Move the busy part of the day from 30 to 100, then to 5. Nothing else changes, and at 5 a token costs twenty times as much as at 100.
:::

Take the price from the [provider table](@provider-table). The number of tokens a second must come from [your own load test](@load-test), because no data sheet has it. The lesson behind this sum is about [the GPU bill](@gpu-bill).

## API or your own GPU?

An API costs nothing when nobody asks. A rented GPU costs the same all day. Somewhere the two lines cross.

::: widget api-or-own
Set the price of the API to 0.2 dollars, and then to 3. With the low price, one GPU cannot write enough tokens in a day to pay for itself.
:::

The sum leaves out your own time: keeping a server alive, safe and up to date is work. When renting is worth it anyway is the subject of [API, rent or own](@api-rent-own).

The formulas themselves stand in [Sums on one page](@one-page).
