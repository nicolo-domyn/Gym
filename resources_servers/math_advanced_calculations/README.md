# Description

1. Environment: This is a tool use - multi step agentic environment involving math problems. 
2. Domain: Math
3. Example prompt: Get me the values for sin(2.0), (1.0 / 1.0), (8.0 + 3.0), (2.0 - 5.0), and (8.0 * 0.0).

Commands - 
Spin up server:

```
gym env start \
    --model-type openai_model \
    --resources-server math_advanced_calculations
```

Collect trajectories:
```
gym eval run --no-serve \
    --agent math_advanced_calculations_simple_agent \
    --input resources_servers/math_advanced_calculations/data/train.jsonl \
    --output results/math_advanced_calculations_trajectory_collection.jsonl \
   --limit 1
```

Data links: https://huggingface.co/datasets/nvidia/Nemotron-RL-math-advanced_calculations 

# Verifier

The reward is 1 when every requested value appears among the numbers of the last assistant
message (exactly, or visibly rounded to at least two decimals) and in the tool outputs. The
order of the values and the other numbers in the message are not checked, and there is no
answer tag: the finer-flows system prompt only asks to state each value "in the requested
order, exactly as the tool returned it". So a message that gives the tool's value and then a
"corrected" one (a retraction) still scores 1. The all-staged-v3.1 audit found 15 such
rollouts, so the check is left as is. If it grows, the cheapest tightening is to grade, for
each requested value, the last number the message gives for it; an `<answer>` tag would need a
finer-flows prompt change too.

# Licensing information
Code: Apache 2.0
Data: Apache 2.0

Dependencies
- nemo_gym: Apache 2.0
