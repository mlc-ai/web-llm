### Demos - Function calling

Run `npm install` first, followed by `npm start`.

Note if you would like to hack WebLLM core package,
you can change web-llm dependencies as `"file:../../.."`, and follow the build from source
instruction in the project to build webllm locally. This option is only recommended
if you would like to hack WebLLM core package.

WebLLM does not modify the request you pass, so you can send the same one again, for example to retry:

```ts
const request: webllm.ChatCompletionRequestNonStreaming = {
  messages: [{ role: "user", content: "What is the weather in Tokyo?" }],
  tools,
};
let reply = await engine.chat.completions.create(request);
if (!reply.choices[0].message.tool_calls?.length) {
  reply = await engine.chat.completions.create(request);
}
```
