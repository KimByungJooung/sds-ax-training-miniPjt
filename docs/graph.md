# Q&A 그래프 구조

`python -m src.graph`로 생성 (src/graph.py).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guard(input_guard)
	refuse(refuse)
	agent(agent)
	output_guard(output_guard)
	finalize(finalize)
	ask_web(ask_web)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guard;
	agent --> output_guard;
	ask_web -.-> __end__;
	ask_web -.-> agent;
	finalize -.-> __end__;
	finalize -.-> ask_web;
	input_guard -.-> agent;
	input_guard -.-> refuse;
	output_guard -.-> agent;
	output_guard -.-> finalize;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
