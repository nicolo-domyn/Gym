# Description

A model server for any OpenAI-compatible endpoint.

Set `proxy` to send the upstream requests of this server through an HTTP proxy, for example to reach an external API from a cluster without direct internet access.
Only this server uses the proxy. Other servers and the policy model connect directly.

## Shared judge model

`configs/judge_model.yaml` declares a `judge_model` server that reads its endpoint from the environment: `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` and `JUDGE_PROXY`.
A resources server that scores with an LLM judge can use it:

```yaml
judge_model_server:
  type: responses_api_models
  name: judge_model
```

Add `responses_api_models/openai_model/configs/judge_model.yaml` to the config paths of the run.
All judged resources servers of the run then share one judge.


# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
