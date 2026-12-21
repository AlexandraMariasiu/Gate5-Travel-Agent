# Gate5: Project Timeline & Task Distribution

## Week 7 - Collect place data and travel guides, prepare initial Golden Dataset cases, and set up candidate SLMs in LM Studio.

| Task | Assigned to | Description | Status | PR |
|---|---|---|---|---|
| 1 | Amalia | Collect real tourist attractions in Rome and create a structured dataset with categories, coordinates and opening hours. | Completed | [#8](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/8) |
| 2 | Nati | Collect travel guides, blog articles and Reddit discussions to build the initial RAG document collection. | Completed | [#5](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/5), [#6](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/6), [#7](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/7) |
| 3 | Alexia | Prepare the initial Golden Dataset with travel requests, expected behaviour and validation criteria. | Completed | [#9](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/9) |
| 4 | Alexandra | Set up Qwen 2.5 and Llama 3.2 in LM Studio and test communication with both models through Python. | Completed | [#4](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/4) |
| 5 | Denisa | Set up the project structure and define shared data models for places, itineraries and test cases. | Completed | [#3](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/3) |

## Week 8 - Implement place search functions, basic RAG retrieval, and the Python connection to the SLM. Start developing a simple itinerary generator.

| Task | Assigned to | Description | Status | PR |
|---|---|---|---|---|
| 1 | Amalia | Implement functions for searching, filtering and retrieving places from the existing dataset. | Completed | [#13](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/13) |
| 2 | Nati | Build the basic RAG pipeline by chunking documents, generating embeddings and implementing semantic search. | Completed | [#12](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/12) |
| 3 | Alexia | Implement automated tests to check the validity of the datasets and shared data models. | Completed | [#14](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/14) |
| 4 | Alexandra | Implement a reusable SLM client and extract structured trip preferences from user messages, with validation and automated tests. | Completed | [#10](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/10) |
| 5 | Denisa | Implement a basic itinerary generator that selects relevant places and distributes them across the requested days. | Completed | [#11](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/11) |

## Week 9 - Develop the agent, connect it to the SLM and place data, and implement basic itinerary validation. Compare the candidate models.

| Task | Assigned to | Description | Status | PR |
|---|---|---|---|---|
| 1 | Amalia | Implement itinerary validation and extend place search filters. | Completed | [#18](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/18) |
| 2 | Nati | Implement agent orchestration and core guardrails. | Completed | [#19](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/19) |
| 3 | Alexia | Implement the extraction evaluation framework and define shared evaluation metrics and result formats. | Completed | [#15](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/15) |
| 4 | Alexandra | Compare candidate SLMs, analyze their performance, select a base model for fine-tuning and verify GPU availability. | Completed | [#17](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/17) |
| 5 | Denisa | Integrate the itinerary generator and improve spatial grouping, activity scheduling and pace handling. | Completed | [#16](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/16) |

## Week 10 - Integrate RAG and MCP tools, implement itinerary state management, build the first chat prototype, and validate the fine-tuning pipeline.

| Task | Assigned to | Description | Status | PR |
|---|---|---|---|---|
| 1 | Amalia | Implement the FastMCP server exposing the four core travel tools and add end-to-end MCP stdio integration tests. | Completed | [#24](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/24) |
| 2 | Nati | Improve RAG retrieval with metadata filtering and relevance thresholds, implement grounded Q&A with citations, and integrate and optimize the persistent MCP stdio client. | Completed | [#22](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/22), [#25](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/25) |
| 3 | Alexia | Expand the Golden Dataset, freeze the held-out evaluation split, and prepare and validate SFT Dataset Part 1 for request extraction and grounded RAG Q&A. | Completed | [#23](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/23) |
| 4 | Alexandra | Validate the QLoRA fine-tuning pipeline on Kaggle, export the smoke-tested model to GGUF, integrate it into LM Studio, and prepare the tool-selection evaluation dataset. | Completed | [#20](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/20) |
| 5 | Denisa | Implement TripState persistence and a Streamlit chat interface with itinerary visualization, pinned activities, source citations, and uncertainty warnings. | Completed | [#21](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/21) |

## Week 11 - Complete core chatbot functionality, implement targeted itinerary modifications, improve validation and retrieval, and evaluate the first fine-tuned model.

| Task | Assigned to | Description | Status    | PR |
|---|---|---|-----------|---|
| 1 | Amalia | Improve seasonal and holiday opening-hours parsing, implement edit validation and pinned-stop protection checks, extend place-name matching, and expand MCP integration tests. | Completed | [#31](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/31) |
| 2 | Nati | Run RAG-E1 and RAG-E2 experiments, fix intent routing and multi-turn request handling, align RAG prompts with the training format, implement SLM-based candidate ranking, and extend MCP integration. | Completed | [#32](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/32), [#33](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/33) |
| 3 | Alexia | Complete SFT Dataset Part 2 for edit extraction and tool selection, enforce anti-leakage checks, and implement the automated six-check Golden Dataset evaluator. | Completed | [#29](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/29) |
| 4 | Alexandra | Align training and inference prompts, fix request extraction issues, fine-tune Qwen 2.5 3B on SFT Part 1, publish the V1 GGUF model on Hugging Face, implement structured edit extraction, and evaluate model extraction and MCP tool-selection performance. | Completed | [#27](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/27) |
| 5 | Denisa | Implement targeted itinerary modifications with edit-locality and pinned-stop protection, improve itinerary ranking, integrate persistent MCP into Streamlit, fix proximity-based edits to avoid adding the reference landmark itself, and resolve UI and state-management issues. | Completed | [#28](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/28), [#30](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/30) |

## Week 12 (Progress Review) - Improve agent reliability, evaluate the multi-task fine-tuned model, address development-set failures, and prepare a reproducible demo.

| Task | Assigned to | Description | Status | PR |
|---|---|---|---|---|
| 1 | Amalia | Remove false opening-hours warnings on trips without a date, add a single-place opening-hours check, and harden validation edge cases with tests. | In Progress | - |
| 2 | Nati | Implement SLM-based intent classification and itinerary explanations, improve RAG retrieval with fixed-word chunking and city filtering, support single-place opening-hours queries, indoor-only trips and short planning windows, add semantic category matching, strengthen MCP guardrails, document agent workflows, and extend multi-city coverage. | In Progress | [#34](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/34), [#37](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/37), [#38](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/38) |
| 3 | Alexia | Implement the Golden Dataset development-set evaluation runner, audit Base Qwen and V1 performance, analyze intent classification failures, prepare SFT Dataset Part 3 with 45 targeted examples, and extend dataset validation and anti-leakage checks. | Completed | [#35](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/35) |
| 4 | Alexandra | Improve SLM client reliability, fine-tune Qwen 2.5 3B V2 using multi-task QLoRA on 171 examples across five tasks, publish the GGUF model on Hugging Face, implement a unified evaluation runner, compare Base, V1 and V2 across extraction, MCP tool selection and intent classification, run edit and RAG smoke tests, and document training reproducibility and failure analysis. | Completed | [#39](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/39) |
| 5 | Denisa | Improve the Streamlit interface with collapsible notes, an active model badge and dynamic city information, fix itinerary editing and LM Studio error handling, update the README and project timeline, and prepare the Progress Review demo script. | Completed | [#36](https://github.com/AlexandraMariasiu/Gate5-Travel-Agent/pull/36) |

## Week 13 - Complete evaluation experiments, analyze failures, and compare the base and fine-tuned models.

## Week 14 (Final Presentation) - Finalize documentation and prepare the presentation and live demonstration.
