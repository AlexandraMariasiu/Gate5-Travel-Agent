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

## Week 10 - Integrate RAG and MCP tools, implement itinerary state management, and add a simple chat interface. Start preparing training examples for fine-tuning.

## Week 11 - Implement itinerary modifications, improve validation, and start evaluating RAG configurations. Continue preparing training examples.

## Week 12 (Progress Review) - Test the application, fix major issues, and prepare a reproducible demo. Start a small fine-tuning experiment.

## Week 13 - Complete evaluation experiments, analyze failures, and compare the original and fine-tuned SLM if fine-tuning was successful.

## Week 14 (Final Presentation) - Finalize documentation and prepare the presentation and live demonstration.
