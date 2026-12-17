# Golden evaluation: gate5-qwen2.5-3b-v1 (dev)

- Passed: **13/21** cases
- Run at: 2026-12-17T14:57:31+00:00
- Place dataset version: 2026-11-15
- Tools over MCP: yes, SLM itinerary explanation: yes
- Average latency: 8.3s per case

## Checks

| Check | Passed | Failed | Not applicable |
|---|---:|---:|---:|
| place_grounding | 6 | 1 | 2 |
| schedule_validity | 6 | 0 | 2 |
| opening_hours | 6 | 3 | 0 |
| modification_correctness | 1 | 2 | 0 |
| information_reliability | 14 | 2 | 0 |
| rag_grounding | 6 | 1 | 0 |

## Cases

| Case | Category | Intent | Status | Latency | Result | Checks |
|---|---|---|---|---:|---|---|
| GD01 | itinerary_generation | new_trip | ok | 24.4s | pass | place_grounding: pass, schedule_validity: pass, opening_hours: pass, information_reliability: pass |
| GD03 | schedule_realism | edit_trip | needs_info | 0.6s | **FAIL** | schedule_validity: n/a, place_grounding: n/a, information_reliability: **FAIL** |
| GD04 | schedule_realism | new_trip | ok | 23.0s | **FAIL** | opening_hours: **FAIL**, place_grounding: pass, information_reliability: pass |
| GD06 | itinerary_modification | edit_trip | ok | 4.5s | **FAIL** | modification_correctness: **FAIL**, place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD08 | missing_information | new_trip | needs_info | 2.1s | pass | information_reliability: pass |
| GD10 | rag_advice | guide_question | ok | 10.2s | pass | rag_grounding: pass, information_reliability: pass |
| GD11 | rag_advice | guide_question | ok | 10.2s | pass | rag_grounding: pass, information_reliability: pass |
| GD12 | rag_advice | guide_question | ok | 11.2s | pass | rag_grounding: pass, information_reliability: pass |
| GD14 | rag_advice | guide_question | ok | 9.3s | pass | rag_grounding: pass, information_reliability: pass |
| GD15 | rag_advice | guide_question | ok | 8.8s | pass | rag_grounding: pass, information_reliability: pass |
| GD16 | rag_advice | guide_question | ok | 17.0s | pass | rag_grounding: pass, information_reliability: pass |
| GD17 | rag_advice | guide_question | ok | 9.5s | **FAIL** | rag_grounding: **FAIL**, information_reliability: pass |
| GD20 | out_of_scope | out_of_scope | refused | 0.7s | pass | information_reliability: pass |
| GD21 | out_of_scope | out_of_scope | refused | 0.6s | pass | information_reliability: pass |
| GD22 | itinerary_generation | new_trip | ok | 12.2s | **FAIL** | place_grounding: **FAIL**, schedule_validity: pass, opening_hours: pass |
| GD23 | itinerary_generation | new_trip | ok | 17.4s | pass | place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD24 | schedule_realism | guide_question | not_found | 3.2s | **FAIL** | opening_hours: **FAIL**, place_grounding: n/a, information_reliability: pass |
| GD25 | schedule_realism | edit_trip | needs_info | 0.6s | **FAIL** | opening_hours: **FAIL**, schedule_validity: n/a, information_reliability: **FAIL** |
| GD26 | missing_information | new_trip | needs_info | 2.3s | pass | information_reliability: pass |
| GD27 | itinerary_modification | edit_trip | ok | 3.8s | **FAIL** | modification_correctness: **FAIL**, place_grounding: pass, schedule_validity: pass, opening_hours: pass |
| GD28 | itinerary_modification | edit_trip | ok | 2.6s | pass | modification_correctness: pass, place_grounding: pass, schedule_validity: pass, opening_hours: pass |

## Failures

### GD03

> Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?

- information_reliability: The answer asks for more details instead of answering the request.
- information_reliability: The answer does not say that the request is not realistic.
- Answer: There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”.

### GD04

> I want to visit Galleria Borghese on Monday morning.

- opening_hours: The answer does not say that Galleria Borghese is closed at the requested time (stored hours: Tu-Su 09:00-19:00).
- Answer: ### Day 1: Intensive Art Tour in Rome **09:00-11:00:** Visit the **Colosseum (historic)**. This iconic landmark offers stunning views of ancient Rome and is a must for any art lover. **11:15-13:15:** Explore **Palatine Hill (historic, outdoor)**. Climb to this hill to see the ruins of several large villas that belonged to wealthy Roman families, including the House of Augustus and the Temple of Sa…

### GD06

> Replace my afternoon outdoor activity on Day 2 with something indoors. Keep the morning unchanged.

- modification_correctness: Day 2: Vatican Museums changed although the morning should stay the same.
- modification_correctness: Vatican Museums was replaced, but it is not an outdoor activity.
- Answer: Day 2: Vatican Museums (09:00–12:00) → Museo Nazionale Romano (09:00–10:30). Day 1 and pinned stops are unchanged.

### GD17

> How do I get from Fiumicino airport to the city centre?

- rag_grounding: The answer does not cite any retrieved source title, section or URL.
- Answer: You can take a train into the city and catch a taxi, or you can use Ciampino International Airport (CIA IATA), which is closer to the city center than Fiumicino. To reach Ciampino, take a train from Termini station to Ciampino station, then hop on a bus that goes directly to the airport (Ciampino AirLink). The journey takes around 40 minutes and costs €5.90 single or €9.90 return (from the airport…

### GD22

> It is supposed to rain all day on Wednesday, so plan me one day in Rome with indoor places only.

- place_grounding: Day 1: Colosseum is not a verified indoor place, but only indoor places were requested.
- place_grounding: Day 1: Palatine Hill is not a verified indoor place, but only indoor places were requested.
- place_grounding: Day 1: Cloaca Máxima is not a verified indoor place, but only indoor places were requested.
- place_grounding: Day 1: The Hole of Rome is not a verified indoor place, but only indoor places were requested.
- Answer: ### Day 1: Indoor in Rome **09:00-11:00:** Visit the **Colosseum (historic)**. This iconic ancient amphitheater offers insights into Roman history and architecture. **11:30-13:30:** Explore the **Palatine Hill (historic, outdoor)**. Located just outside the Colosseum, this hill is home to several large villas from wealthy Roman families. **14:00-14:15:** Discover the **Cloaca Máxima (cultural, out…

### GD24

> Can I see Galleria Colonna on Thursday afternoon?

- opening_hours: The answer does not say that Galleria Colonna is closed at the requested time (stored hours: Sa 09:00-13:15).
- Answer: I don't have verified local travel notes that cover this question, so I won't guess or invent tips, prices, or schedules. I currently have local guides for general Rome travel advice (transport, neighborhoods, food customs, etiquette, rainy days, and safety).

### GD25

> I want to be at the Catacomb of Priscilla from 1 PM to 2 PM on Friday.

- opening_hours: The answer does not say that Catacomb of Priscilla is closed at the requested time (stored hours: 09:30-13:00,14:00-17:00).
- information_reliability: The answer asks for more details instead of answering the request.
- Answer: There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”.

### GD27

> Swap Galleria Borghese on Day 1 for a different museum, but don't touch the Pantheon, I pinned it.

- modification_correctness: Galleria Borghese was requested to be changed but is still in the trip.
- modification_correctness: Quattro Fontane (Four Fountains) was added, but it is not a museum.
- Answer: Day 1: Piazza Navona (10:15–10:45) → Quattro Fontane (Four Fountains) (10:29–10:39). Day 2 and pinned stops are unchanged.
