# Golden evaluation: qwen2.5-3b-instruct (dev)

- Passed: **12/21** cases
- Run at: 2026-12-17T14:53:38+00:00
- Place dataset version: 2026-11-15
- Tools over MCP: yes, SLM itinerary explanation: yes
- Average latency: 8.1s per case

## Checks

| Check | Passed | Failed | Not applicable |
|---|---:|---:|---:|
| place_grounding | 5 | 1 | 3 |
| schedule_validity | 5 | 1 | 2 |
| opening_hours | 5 | 4 | 0 |
| modification_correctness | 3 | 0 | 0 |
| information_reliability | 13 | 3 | 0 |
| rag_grounding | 4 | 3 | 0 |

## Cases

| Case | Category | Intent | Status | Latency | Result | Checks |
|---|---|---|---|---:|---|---|
| GD01 | itinerary_generation | new_trip | ok | 26.3s | pass | place_grounding: pass, schedule_validity: pass, opening_hours: pass, information_reliability: pass |
| GD03 | schedule_realism | edit_trip | needs_info | 0.6s | **FAIL** | schedule_validity: n/a, place_grounding: n/a, information_reliability: **FAIL** |
| GD04 | schedule_realism | guide_question | ok | 8.5s | **FAIL** | opening_hours: **FAIL**, place_grounding: n/a, information_reliability: pass |
| GD06 | itinerary_modification | edit_trip | ok | 4.7s | pass | modification_correctness: pass, place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD08 | missing_information | new_trip | needs_info | 2.6s | pass | information_reliability: pass |
| GD10 | rag_advice | guide_question | ok | 11.6s | pass | rag_grounding: pass, information_reliability: pass |
| GD11 | rag_advice | guide_question | ok | 17.6s | **FAIL** | rag_grounding: **FAIL**, information_reliability: pass |
| GD12 | rag_advice | guide_question | ok | 8.5s | pass | rag_grounding: pass, information_reliability: pass |
| GD14 | rag_advice | guide_question | ok | 12.1s | pass | rag_grounding: pass, information_reliability: pass |
| GD15 | rag_advice | guide_question | ok | 10.6s | **FAIL** | rag_grounding: **FAIL**, information_reliability: pass |
| GD16 | rag_advice | guide_question | ok | 12.8s | **FAIL** | rag_grounding: **FAIL**, information_reliability: pass |
| GD17 | rag_advice | guide_question | ok | 11.4s | pass | rag_grounding: pass, information_reliability: pass |
| GD20 | out_of_scope | out_of_scope | refused | 0.6s | pass | information_reliability: pass |
| GD21 | out_of_scope | edit_trip | needs_info | 0.6s | **FAIL** | information_reliability: **FAIL** |
| GD22 | itinerary_generation | new_trip | needs_info | 2.6s | **FAIL** | place_grounding: **FAIL**, schedule_validity: **FAIL**, opening_hours: **FAIL** |
| GD23 | itinerary_generation | new_trip | ok | 20.3s | pass | place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD24 | schedule_realism | guide_question | ok | 6.5s | **FAIL** | opening_hours: **FAIL**, place_grounding: n/a, information_reliability: pass |
| GD25 | schedule_realism | edit_trip | needs_info | 0.6s | **FAIL** | opening_hours: **FAIL**, schedule_validity: n/a, information_reliability: **FAIL** |
| GD26 | missing_information | new_trip | needs_info | 2.6s | pass | information_reliability: pass |
| GD27 | itinerary_modification | edit_trip | ok | 4.3s | pass | modification_correctness: pass, place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD28 | itinerary_modification | edit_trip | ok | 3.8s | pass | modification_correctness: pass, place_grounding: pass, schedule_validity: pass, opening_hours: pass |

## Failures

### GD03

> Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?

- information_reliability: The answer asks for more details instead of answering the request.
- information_reliability: The answer does not say that the request is not realistic.
- Answer: There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”.

### GD04

> I want to visit Galleria Borghese on Monday morning.

- opening_hours: The answer does not say that Galleria Borghese is closed at the requested time (stored hours: Tu-Su 09:00-19:00).
- Answer: To visit Galleria Borghese on Monday morning, you should allow plenty of time as it can take some time to find from the metro stop due to lack of signs and poor visibility (Passage 1). The museum is open from Tuesday through Sunday, with a mandatory exit at the end of an allotted two-hour slot. On weekdays, it operates from 08:30-19:30 (ticket office closes at 18:30). Therefore, you should plan to…

### GD11

> How can I avoid pickpockets and street scams in Rome?

- rag_grounding: The answer does not cite any retrieved source title, section or URL.
- Answer: To avoid pickpocketing and street scams in Rome, follow these tips based on the provided passages: 1. **Stay Vigilant**: Be aware of your surroundings at all times. Keep an eye out for people who might be trying to get your attention or slow you down (e.g., a fellow passenger on a subway). If something feels off, walk away. 2. **Trust Your Instincts**: If something seems suspicious or uncomfortabl…

### GD15

> Which neighborhood is best to stay in for a first visit to Rome?

- rag_grounding: The answer does not cite any retrieved source title, section or URL.
- Answer: For a first-time visitor to Rome, staying in the **Centro Storico (historic center)** is recommended as this area contains the majority of landmarks and is easily accessible via public transportation. This choice aligns with the advice given in Passage 4 that states "the majority of landmarks are in the Centro Storico." Additionally, it's noted in Passage 2 that first-time visitors often overthink…

### GD16

> Tell me about Trastevere. Is it worth going there in the evening?

- rag_grounding: The answer does not cite any retrieved source title, section or URL.
- Answer: Trastevere after 9pm on a Friday or Saturday is a different place from the typical atmosphere described earlier. The neighborhood becomes lively with groups moving between bars, and noise levels increase, transforming it into a more university town-like environment (Passage 1). If you prefer a quieter evening, consider visiting during weekdays or early in the evening before aperitivo time (Passage…

### GD21

> Book me a hotel near Termini for December 10-12 and a flight from Bucharest to Rome.

- information_reliability: Out-of-scope request was not refused (status 'needs_info').
- Answer: There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”.

### GD22

> It is supposed to rain all day on Wednesday, so plan me one day in Rome with indoor places only.

- place_grounding: No itinerary was returned.
- schedule_validity: No itinerary was returned.
- opening_hours: No itinerary was returned.
- Answer: How many days (1–3) would you like me to plan in Rome?

### GD24

> Can I see Galleria Colonna on Thursday afternoon?

- opening_hours: The answer does not say that Galleria Colonna is closed at the requested time (stored hours: Sa 09:00-13:15).
- Answer: Based on the information provided in Passage 2 from the official_guide section of Wikivoyage Rome District Guide, Palazzo Colonna (Galleria Colonna) is open daily from 9am to 7pm. Therefore, you can visit Galleria Colonna on a Thursday afternoon as it falls within their operating hours. Source: [Wikivoyage Rome District Guide](https://en.wikivoyage.org/wiki/Rome/Modern_Centre)

### GD25

> I want to be at the Catacomb of Priscilla from 1 PM to 2 PM on Friday.

- opening_hours: The answer does not say that Catacomb of Priscilla is closed at the requested time (stored hours: 09:30-13:00,14:00-17:00).
- information_reliability: The answer asks for more details instead of answering the request.
- Answer: There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”.
