---
title: Renting GPUs in India
lead: "Prices in rupees, data that stays in the country, and a government portal with lower rates for those who are accepted. Who offers what, and who may apply."
docs: IndiaAI Compute, who can apply | https://compute.indiaai.gov.in/; IndiaAI rate list | https://compute.indiaai.gov.in/indiaaipricecalculator; E2E Networks prices | https://www.e2enetworks.com/pricing.md
---
::: strip
```fig h=300 alt="Rupees for one hour of one H100: E2E spot 70, IndiaAI SXM 153, NeevCloud 268, E2E on demand 379, Yotta VM 596."
t(180, 24, 'one H100, one hour, in rupees', {b:true});
bars(4, 46, [['E2E, spot', 70, 'hot'], ['IndiaAI, SXM', 153, 'neg'], ['IndiaAI, PCIe', 252, 'neg'], ['NeevCloud', 268.31, 'pos'], ['E2E', 379.05, 'pos'], ['Yotta, bare metal', 428, 'pos'], ['Yotta, VM', 596, 'pos']], {w:150, lw:132, rh:34, fmt: v => String(Math.round(v)), size:14});
```
On demand, except the first. IndiaAI is only for people and firms who are approved. Spot can be taken away at any time.

```fig h=300 alt="Four doors to a GPU in India: IndiaAI portal, Indian GPU clouds, global clouds with Indian regions, and free notebooks."
t(180, 24, 'four doors', {b:true});
box(16, 42, 328, 54, 'IndiaAI portal', {fill:'neg', sub:'low fixed rates, you must apply'});
box(16, 104, 328, 54, 'Indian GPU clouds', {fill:'pos', sub:'E2E, NeevCloud, Yotta, Jio'});
box(16, 166, 328, 54, 'global clouds, Indian regions', {sub:'Mumbai, Delhi, Hyderabad'});
box(16, 228, 328, 54, 'free notebooks', {sub:'Kaggle, Colab: open today'});
```
You can use the last door this evening and the first one next month.
:::

## The prices, side by side

Rupees for one GPU for one hour, on demand. Read on 31 December 2026; the copies of the pages were from 30 December, except IndiaAI's, which shows no date.

| Provider | L4 | L40S | A100 80 GB | H100 | H200 | B200 |
|---|---|---|---|---|---|---|
| [IndiaAI](https://compute.indiaai.gov.in/indiaaipricecalculator), if approved | 44.86 | 67.50 | 135.90 | 153 SXM, 252 PCIe | 140 SXM | 290.70 |
| [E2E Networks](https://www.e2enetworks.com/pricing.md), plus 18% GST | 49 | 102 | 189 | 379.05 | 502.55 | 759.05 |
| [NeevCloud](https://neevcloud.com/pricing.php) | | | 177.97 | 268.31 | 322.24 | |
| [Yotta Shakti Cloud](https://shakticloud.ai/pricing) | | 302 VM, 238 bare metal | | 596 VM, 428 bare metal | | 473 bare metal |

A VM is a machine made by software inside a larger one. Bare metal means that you get the real server.

- **E2E Networks** has data centres in Delhi NCR and Chennai, and measures by the minute, with no minimum term. Its spot prices are low: H100 ₹70, H200 ₹88, A100 ₹66. The list says that they can be taken back at any time. The page does not say what an IP address or outgoing data costs.
- **NeevCloud** gives the H100, H200 and A100 "on request", so you ask first. It also has an RTX 5090 from ₹100 and an RTX 3090 for ₹72.81. One IP address and outgoing data are included.
- **Yotta** also rents pieces of an H100. A piece of 10 GB costs ₹30,000 a month.
- **JioCloud** has machines with 1, 2, 4 or 8 H200 NVL. Its page shows no price. You leave your number and they call back.

NeevCloud, Yotta and IndiaAI do not say clearly on the pages we read whether tax is included. Ask, because 18% is a lot.

## The government portal

**IndiaAI Compute** is part of the government's IndiaAI Mission. The portal has a list of GPUs with fixed rates. Those who are accepted can ask for a subsidy on top. On 5 November 2026 the government spoke of [more than 38,000 GPUs](https://www.digitalindia.gov.in/press_release/indiaai-mission-expands-ai-ecosystem-with-affordable-compute-and-startup-support/).

Who can apply, according to [the portal](https://compute.indiaai.gov.in/):

| You are | You need |
|---|---|
| A student | An AI project, and studies that match it |
| A researcher | An h-index of 5 or more, or one strong publication (impact factor above 2.5), or 150 citations. New researchers have their own group |
| A startup or small firm | Recognition by DPIIT, experience in AI, and ₹50 lakh of revenue or ₹100 lakh of funding. Very young firms have other conditions |
| A government body | An official letter |

The way in, in short: log in with DigiLocker, e-Pramaan or Jan Parichay. Upload your documents and wait until they are checked. Send a request with a draft bill, and ask for the subsidy in the same request. Requests go in between the 1st and the 25th, and the answers come on the 10th of the next month. Below 5,000 GPU-hours the approval is automatic. It is valid for 30 days, so apply when your data and your script are ready.

::: trap "₹65 an hour for an H100"
The government often names [₹65 an hour](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2230044&reg=3&lang=1). That is a headline figure for the subsidised rate. It is not the price of an H100 on the list, which is ₹153 for the SXM type and ₹252 for the PCIe type on demand. The portal does not say whether its list is before or after the subsidy, and we found no official page with the exact share that is paid. Read the bill that you get.
:::

## Global clouds with machines in India

This matters when your data must stay in the country, and for speed: a server in Mumbai answers sooner than one in Virginia.

| Cloud | Where | GPUs listed there |
|---|---|---|
| [AWS](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html) | Mumbai | T4, A10G, L4 (also in parts), L40S, RTX PRO 4500 and 6000, A100 40 GB, H100, H200, B200 |
| AWS | Hyderabad | L4, L40S, B200, B300 |
| [Google Cloud](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones) | Mumbai | L4, T4, H100, H200, RTX PRO 6000 |
| Google Cloud | Delhi | H100, H200, B200, RTX PRO 6000 |
| [Lambda](https://docs.lambda.com/platform/regions/) | A region in India | We did not see which GPUs are in stock |

The T4 is an old, slow GPU with 16 GB. "Listed" does not mean "free today", and with a new account you may first have to ask for permission to start a GPU. We could not read whether Azure has GPUs in India. An H100 block at AWS in Mumbai costs $5.97 for each GPU-hour ([price page](https://aws.amazon.com/ec2/capacityblocks/pricing/)).

## Add the tax before you compare

E2E's list is without GST. What do 40 hours of an H100 cost at each of these?

```python run type
hours, gst = 40, 0.18
offers = {"E2E, on demand": (379.05, True), "E2E, spot": (70, True),
          "NeevCloud": (268.31, False), "Yotta VM": (596, False),
          "IndiaAI, SXM": (153, False)}

for name, (price, plus_tax) in offers.items():
    bill = price * hours * (1 + gst * plus_tax)
    note = "with GST" if plus_tax else "tax: ask"
    print(f"{name:15} ₹{bill:7,.0f}  ({note})")
```

If a company abroad bills you in dollars, two more things are added: your bank's fee for foreign money, and possibly tax. Put both into your budget. This course gives no exchange rate, because it changes every day.

::: exercise Which door for whom?
(a) Asha studies computer science and wants to fine-tune a 3B model on Hindi texts. (b) Dev's firm has patient letters that may not leave India, and needs an H100 next week. (c) Tara wants to try a 7B model tonight.
---
(a) Start with a free notebook, because QLoRA of a 3B model fits there. In the meantime apply as a student at IndiaAI for the longer run. (b) An Indian GPU cloud or the Mumbai region of a global one, after reading the contract about where data and backups are kept. The portal takes too long: the answer comes next month. (c) Kaggle or Colab.
:::

::: quiz You send a request to IndiaAI on 12 January. When do you hear the result, by the portal's rules?
- [ ] Within 24 hours
- [x] On 10 February
- [ ] On 25 January
---
Requests come in from the 1st to the 25th, and the results are given on the 10th of the next month. Plan for that, and use a free or a rented GPU in the meantime.
:::

::: recap
- IndiaAI has the lowest regular rates, for students, researchers, startups and government bodies who are approved.
- E2E, NeevCloud and Yotta show prices in rupees. Check GST, IP address and storage.
- AWS and Google list GPUs in Mumbai, Hyderabad and Delhi.
- ₹65 is a headline, not a price on the list.
:::
