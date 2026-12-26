import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ChatConfig, Role } from "../src/config";
import {
  compareConversationObject,
  getConversation,
  getConversationFromChatCompletionRequest,
} from "../src/conversation";
import { describe, expect, test } from "@jest/globals";
import {
  llama2ChatConfigJSONString,
  minicpm5ChatConfigJSONString,
  phi3_5VisionChatConfigJSONString,
  qwen3ChatConfigJSONString,
} from "./constants";
import {
  ChatCompletionContentPartImage,
  ChatCompletionMessageParam,
  ChatCompletionRequest,
} from "../src/openai_api_protocols";

describe("Test basic conversation loading and getPromptArray", () => {
  test("Test from json", () => {
    const config_json = JSON.parse(llama2ChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const conversation = getConversation(config.conv_template);
    const config_obj = conversation.config;

    expect(config_obj.system_template).toEqual(
      "[INST] <<SYS>>\n{system_message}\n<</SYS>>\n\n",
    );
    expect(config_obj.system_message).toEqual(
      "You are a helpful, respectful and honest assistant.",
    );
    expect(config_obj.roles.user).toEqual("[INST]");
    expect(config_obj.roles.assistant).toEqual("[/INST]");
    expect(config_obj.role_templates?.user).toEqual("{user_message}");
    expect(config_obj.role_templates?.assistant).toEqual("{assistant_message}");
    expect(config_obj.role_content_sep).toEqual(" ");
    expect(config_obj.role_empty_sep).toEqual(" ");
    expect(config_obj.seps).toEqual([" "]);
    expect(config_obj.stop_str).toEqual(["[INST]"]);
    expect(config_obj.stop_token_ids).toEqual([2]);
    expect(config_obj.system_prefix_token_ids).toEqual([1]);
    expect(config_obj.add_role_after_system_message).toBe(false);

    conversation.appendMessage(Role.user, "test1");
    conversation.appendMessage(Role.assistant, "test2");
    conversation.appendMessage(Role.user, "test3");
    conversation.appendReplyHeader(Role.assistant);
    const prompt = conversation.getPromptArray().join("");
    expect(prompt).toEqual(
      "[INST] <<SYS>>\nYou are a helpful, respectful and honest assistant.\n<</SYS>>\n\ntest1 [/INST] test2 [INST] test3 [/INST] ",
    );
  });
});

describe("Test getConversationFromChatCompletionRequest with Qwen3", () => {
  test("Test Qwen3 appendEmptyThinkingReplyHeader", () => {
    const config_json = JSON.parse(qwen3ChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const conversation = getConversation(config.conv_template);

    conversation.appendMessage(Role.user, "test1");
    conversation.appendMessage(Role.assistant, "test2");
    const emptyThinkingBlockStr = "<think>\n\n</think>\n\n";
    conversation.appendEmptyThinkingReplyHeader(
      Role.user,
      emptyThinkingBlockStr,
    );
    const prompt = conversation.getPromptArray().join("");
    expect(prompt).toEqual(
      "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" +
        "<|im_start|>user\n" +
        "test1<|im_end|>\n" +
        "<|im_start|>assistant\n" +
        "test2<|im_end|>\n" +
        "<|im_start|>user\n" +
        emptyThinkingBlockStr,
    );

    const message = emptyThinkingBlockStr + "test3";
    conversation.finishReply(message);
    expect(conversation.messages[conversation.messages.length - 1][2]).toEqual(
      message,
    );
  });
});

describe("Test getConversationFromChatCompletionRequest with MiniCPM5", () => {
  test("Test MiniCPM5 appendEmptyThinkingReplyHeader matches enable_thinking=false", () => {
    const config_json = JSON.parse(minicpm5ChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const conversation = getConversation(config.conv_template);
    const emptyThinkingBlockStr = "<think>\n\n</think>\n\n";

    conversation.appendMessage(Role.user, "test1");
    conversation.appendMessage(Role.assistant, emptyThinkingBlockStr + "test2");
    conversation.appendMessage(Role.user, "test3");
    conversation.appendEmptyThinkingReplyHeader(
      Role.assistant,
      emptyThinkingBlockStr,
    );
    // The HF chat template with enable_thinking=false, minus the BOS that WebLLM adds as a
    // token id (system_prefix_token_ids).
    expect(conversation.getPromptArray().join("")).toEqual(
      "<|im_start|>user\ntest1<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n\n</think>\n\ntest2<|im_end|>\n" +
        "<|im_start|>user\ntest3<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
  });
});

describe("Test getConversationFromChatCompletionRequest with image", () => {
  // Constants for testing
  type ImageURL = ChatCompletionContentPartImage.ImageURL;
  const dummySystemPromptStr = "dummy system prompt.";
  const dummyRequestStr = "dummy request.";
  const dummyResponseStr = "dummy response.";
  const imageUrl1 = "https://url1";
  const imageUrl2 = "https://url2";
  const imageUrl3 = "https://url3";
  const singleImageInputMessages: ChatCompletionMessageParam[] = [
    {
      role: "system",
      content: dummySystemPromptStr,
    },
    {
      role: "user",
      content: [
        { type: "text", text: dummyRequestStr },
        {
          type: "image_url",
          image_url: {
            url: imageUrl1,
          },
        },
      ],
    },
  ];

  // system message, single-image user, assistant response, multi-image user
  const multiImageMultiRoundInputMessages: ChatCompletionMessageParam[] = [
    {
      role: "system",
      content: dummySystemPromptStr,
    },
    {
      role: "user",
      content: [
        { type: "text", text: dummyRequestStr },
        {
          type: "image_url",
          image_url: {
            url: imageUrl1,
          },
        },
      ],
    },
    {
      role: "assistant",
      content: dummyResponseStr,
    },
    {
      role: "user",
      content: [
        { type: "text", text: dummyRequestStr },
        {
          type: "image_url",
          image_url: {
            url: imageUrl2,
          },
        },
        {
          type: "image_url",
          image_url: {
            url: imageUrl3,
          },
        },
      ],
    },
  ];

  test("Test compareConversationObject with different image input", () => {
    const config_json = JSON.parse(phi3_5VisionChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    // deep copy
    const messages1 = JSON.parse(JSON.stringify(singleImageInputMessages));
    const messages2 = JSON.parse(JSON.stringify(singleImageInputMessages));
    const messages3 = JSON.parse(JSON.stringify(singleImageInputMessages));
    const messages4 = JSON.parse(JSON.stringify(singleImageInputMessages));
    messages3[1].content[1].image_url.url = "https://a_different_url";
    messages4[1].content[0].text = "a different text";
    const request1: ChatCompletionRequest = { messages: messages1 };
    const request2: ChatCompletionRequest = { messages: messages2 };
    const request3: ChatCompletionRequest = { messages: messages3 };
    const request4: ChatCompletionRequest = { messages: messages4 };
    const conv1 = getConversationFromChatCompletionRequest(
      request1,
      config,
      true,
    );
    const conv2 = getConversationFromChatCompletionRequest(
      request2,
      config,
      true,
    );
    const conv3 = getConversationFromChatCompletionRequest(
      request3,
      config,
      true,
    );
    const conv4 = getConversationFromChatCompletionRequest(
      request4,
      config,
      true,
    );
    expect(compareConversationObject(conv1, conv2)).toEqual(true);
    expect(compareConversationObject(conv1, conv3)).toEqual(false);
    expect(compareConversationObject(conv2, conv3)).toEqual(false);
    expect(compareConversationObject(conv1, conv4)).toEqual(false);
  });

  test("Test getPromptArray with ContentPart array but only a single text", () => {
    // This should be equivalent to `content: dummyRequestStr`
    const config_json = JSON.parse(phi3_5VisionChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const messages1: ChatCompletionMessageParam[] = [
      {
        role: "system",
        content: dummySystemPromptStr,
      },
      {
        role: "user",
        content: [{ type: "text", text: dummyRequestStr }],
      },
    ];
    const messages2: ChatCompletionMessageParam[] = [
      {
        role: "system",
        content: dummySystemPromptStr,
      },
      {
        role: "user",
        content: dummyRequestStr,
      },
    ];
    const request1: ChatCompletionRequest = { messages: messages1 };
    const request2: ChatCompletionRequest = { messages: messages2 };
    const conv1 = getConversationFromChatCompletionRequest(
      request1,
      config,
      true,
    );
    const conv2 = getConversationFromChatCompletionRequest(
      request2,
      config,
      true,
    );
    expect(conv1.getPromptArray()).toEqual([
      dummySystemPromptStr,
      `<|user|>\n${dummyRequestStr}<|end|>\n`,
    ]);
    expect(conv1.getPromptArray()).toEqual(conv2.getPromptArray());
  });

  test("Test getPromptArray with single image input", () => {
    const config_json = JSON.parse(phi3_5VisionChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const messages1 = JSON.parse(JSON.stringify(singleImageInputMessages));
    const request1: ChatCompletionRequest = { messages: messages1 };
    const conv1 = getConversationFromChatCompletionRequest(
      request1,
      config,
      true,
    );
    expect(conv1.getPromptArray(config)).toEqual([
      dummySystemPromptStr, // phi3_5-vision does not have system template
      [
        `<|user|>\n`,
        { url: imageUrl1 } as ImageURL,
        `\n`,
        `${dummyRequestStr}<|end|>\n`,
      ],
    ]);
  });

  test("Test multiple round with multiple image input, with reply header", () => {
    const config_json = JSON.parse(phi3_5VisionChatConfigJSONString);
    const config = { ...config_json } as ChatConfig;
    const messages1 = JSON.parse(
      JSON.stringify(multiImageMultiRoundInputMessages),
    );
    const request1: ChatCompletionRequest = { messages: messages1 };
    const conv1 = getConversationFromChatCompletionRequest(
      request1,
      config,
      true,
    );
    conv1.appendReplyHeader(Role.assistant);
    expect(conv1.getPromptArray(config)).toEqual([
      dummySystemPromptStr, // phi3_5-vision does not have system template
      [
        `<|user|>\n`,
        { url: imageUrl1 } as ImageURL,
        `\n`,
        `${dummyRequestStr}<|end|>\n`,
      ],
      `<|assistant|>\n${dummyResponseStr}<|end|>\n`,
      [
        `<|user|>\n`,
        { url: imageUrl2 } as ImageURL,
        `\n`,
        { url: imageUrl3 } as ImageURL,
        `\n`,
        `${dummyRequestStr}<|end|>\n`,
      ],
      `<|assistant|>\n`,
    ]);
    expect(conv1.getPromptArrayLastRound(config)).toEqual([
      `<|end|>\n`,
      [
        `<|user|>\n`,
        { url: imageUrl2 } as ImageURL,
        `\n`,
        { url: imageUrl3 } as ImageURL,
        `\n`,
        `${dummyRequestStr}<|end|>\n`,
      ],
      `<|assistant|>\n`,
    ]);
  });
});

describe("The last round continues the cached reply", () => {
  test.each([
    ["one separator", ["<|im_end|>\n"], "{assistant_message}"],
    ["user and assistant separators", ["\n\n", "</s>"], "{assistant_message}"],
    ["an ending in the role template", [""], "{assistant_message}</s>"],
    ["both", ["\n"], "{assistant_message}</s>"],
    ["no ending", [""], "{assistant_message}"],
  ])("%s", (_name, seps, assistantTemplate) => {
    const conversation = getConversation({
      system_template: "{system_message}\n",
      system_message: "System",
      roles: { user: "<user>", assistant: "<assistant>" },
      role_templates: {
        user: "[INST]{user_message}[/INST]",
        assistant: assistantTemplate,
      },
      role_content_sep: "\n",
      role_empty_sep: "\n",
      seps,
      stop_str: [],
      stop_token_ids: [2],
    } as any);
    conversation.appendMessage(Role.user, "Question 1");
    conversation.appendReplyHeader(Role.assistant);
    let cached = conversation.getPromptArray().join("");
    for (const round of [1, 2, 3]) {
      // The stop token ends the reply without entering the KV cache.
      conversation.finishReply(`Answer ${round}`);
      cached += `Answer ${round}`;
      conversation.appendMessage(Role.user, `Question ${round + 1}`);
      conversation.appendReplyHeader(Role.assistant);

      const lastRound = conversation.getPromptArrayLastRound();
      expect(conversation.getArtifactPromptSegmentsLastRound()).toEqual(
        lastRound,
      );
      expect(lastRound).not.toContain("");
      cached += lastRound.join("");
      expect(cached).toBe(conversation.getPromptArray().join(""));
    }
  });
});

describe("Manifest prompt segments preserve modality order", () => {
  test("formats Gemma 4 turns without a model-specific WebLLM branch", () => {
    const conversation = getConversation({
      system_template: "<|turn>system\n{system_message}<turn|>\n",
      system_message: "",
      render_empty_system_message: false,
      system_prefix_token_ids: [2],
      add_role_after_system_message: true,
      roles: {
        user: "<|turn>user",
        assistant: "<|turn>model",
      } as Record<Role, string>,
      role_templates: {
        user: "{user_message}",
        assistant: "{assistant_message}",
      },
      seps: ["<turn|>\n"],
      role_content_sep: "\n",
      role_empty_sep: "\n",
      stop_str: ["<turn|>"],
      stop_token_ids: [1, 106],
    });
    const audio = {
      type: "input_audio" as const,
      input_audio: {
        format: "pcm_f32" as const,
        data: new Float32Array([0]),
        sample_rate: 16000,
      },
    };
    conversation.appendMessage(Role.user, [
      { type: "text", text: "What is spoken?" },
      audio,
    ]);
    conversation.appendReplyHeader(Role.assistant);

    expect(conversation.config.system_prefix_token_ids).toEqual([2]);
    expect(conversation.getArtifactPromptSegments()).toEqual([
      "<|turn>user\nWhat is spoken?",
      audio,
      "<turn|>\n",
      "<|turn>model\n",
    ]);

    const defaultBehavior = getConversation({
      ...conversation.config,
      render_empty_system_message: undefined,
    });
    defaultBehavior.appendMessage(Role.user, "Hello");
    defaultBehavior.appendReplyHeader(Role.assistant);
    expect(defaultBehavior.getArtifactPromptSegments()[0]).toBe(
      "<|turn>system\n<turn|>\n",
    );
  });

  test("renders a text message as one string, the same as the prompt array", () => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const conversation = getConversation(config.conv_template);
    conversation.appendMessage(Role.user, "Hello there");
    conversation.appendMessage(Role.assistant, "Hi");
    conversation.appendMessage(Role.user, "How are you?");
    conversation.appendReplyHeader(Role.assistant);
    expect(conversation.getArtifactPromptSegments()).toEqual(
      conversation.getPromptArray(),
    );
    expect(conversation.getArtifactPromptSegmentsLastRound()).toEqual(
      conversation.getPromptArrayLastRound(),
    );
  });

  test("keeps audio inside the role template", () => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const conversation = getConversation({
      ...config.conv_template,
      role_templates: { user: "<start>{user_message}<end>" },
    } as any);
    const audio = {
      type: "input_audio" as const,
      input_audio: {
        format: "pcm_f32" as const,
        data: new Float32Array([0]),
        sample_rate: 16000,
      },
    };
    conversation.appendMessage(Role.user, [
      audio,
      { type: "text", text: "hello" },
    ]);
    conversation.appendReplyHeader(Role.assistant);
    const segments = conversation.getArtifactPromptSegments();
    const audioIndex = segments.indexOf(audio);
    expect(segments[audioIndex - 1]).toMatch(/<start>$/);
    expect(segments[audioIndex + 1]).toMatch(/^hello<end>/);
  });

  test("keeps an image part in place and joins the text around it", () => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const conversation = getConversation({
      ...config.conv_template,
      role_templates: { user: "<start>{user_message}<end>" },
    } as any);
    const image = {
      type: "image_url" as const,
      image_url: { url: "data:image/png;base64,AAAA" },
    };
    const audio = {
      type: "input_audio" as const,
      input_audio: { format: "wav" as const, data: "UklGRg==" },
    };
    conversation.appendMessage(Role.user, [
      image,
      { type: "text", text: "describe" },
      audio,
    ]);
    conversation.appendReplyHeader(Role.assistant);
    const segments = conversation.getArtifactPromptSegments();
    const imageIndex = segments.indexOf(image);
    expect(segments[imageIndex - 1]).toMatch(/<start>$/);
    expect(segments[imageIndex + 1]).toBe("describe");
    expect(segments[imageIndex + 2]).toBe(audio);
    expect(segments[imageIndex + 3]).toMatch(/^<end>/);
  });

  test("fills the function placeholder once, as the prompt array does", () => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const conversation = getConversation({
      ...config.conv_template,
      role_templates: {
        user: "{function_string} {user_message} {function_string}",
      },
    } as any);
    conversation.use_function_calling = true;
    conversation.function_string = "TOOLS";
    conversation.appendMessage(Role.user, "hello");
    conversation.appendReplyHeader(Role.assistant);
    expect(conversation.getArtifactPromptSegments()).toEqual(
      conversation.getPromptArray(),
    );
    expect(conversation.getArtifactPromptSegments().join("")).toContain(
      "TOOLS hello ",
    );
  });

  test("compares native PCM content by value for multi-round reuse", () => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const request = (lastSample: number): ChatCompletionRequest => ({
      messages: [
        {
          role: "user",
          content: [
            {
              type: "input_audio",
              input_audio: {
                format: "pcm_f32",
                data: new Float32Array([0, lastSample]),
                sample_rate: 16000,
              },
            },
          ],
        },
      ],
    });
    const first = getConversationFromChatCompletionRequest(
      request(0.5),
      config,
      true,
    );
    const equal = getConversationFromChatCompletionRequest(
      request(0.5),
      config,
      true,
    );
    const different = getConversationFromChatCompletionRequest(
      request(0.25),
      config,
      true,
    );
    expect(compareConversationObject(first, equal)).toBe(true);
    expect(compareConversationObject(first, different)).toBe(false);
  });
});

const lfm3Conversation = JSON.parse(
  readFileSync(join(__dirname, "fixtures/lfm3-conversation.json"), "utf8"),
) as ChatConfig["conv_template"];

describe("LFM3 history", () => {
  const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
  config.conv_template = lfm3Conversation;

  test.each([
    ["  answer  ", "<think></think>  answer  "],
    ["<think>private</think>\u0085answer\u001c", "<think></think>answer"],
    ["old</think>new</think>\u2003final\u00a0", "<think></think>final"],
    ["x</think>\ufeffanswer\ufeff", "<think></think>\ufeffanswer\ufeff"],
  ])("normalizes %s without mutating the request", (content, expected) => {
    const request: ChatCompletionRequest = {
      messages: [
        { role: "user", content: "first" },
        { role: "assistant", content },
        { role: "user", content: "next" },
      ],
    };
    const conv = getConversationFromChatCompletionRequest(request, config);
    expect(conv.messages[1][2]).toBe(expected);
    expect(request.messages[1].content).toBe(content);
  });

  test.each(["<think>", "<think></think>"])(
    "renders exact LFM3 prefix %s",
    (suffix) => {
      const lfm3Config: ChatConfig = {
        ...config,
        conv_template: {
          ...lfm3Conversation,
          role_empty_sep: "\n" + suffix,
        },
      };
      const conv = getConversationFromChatCompletionRequest(
        {
          messages: [
            { role: "user", content: "first" },
            { role: "assistant", content: "<think>secret</think> answer " },
            { role: "user", content: "next" },
          ],
        },
        lfm3Config,
        true,
      );
      conv.appendReplyHeader(Role.assistant);
      expect(conv.getPromptArray().join("")).toBe(
        "<|im_start|>user\nfirst<|im_end|>\n" +
          "<|im_start|>assistant\n<think></think>answer<|im_end|>\n" +
          "<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n" +
          suffix,
      );
      expect(conv.config.system_prefix_token_ids).toEqual([124894]);
    },
  );

  test("rejects dynamic thinking override and nontext last messages", () => {
    expect(() =>
      getConversationFromChatCompletionRequest(
        {
          messages: [{ role: "user", content: "hi" }],
          extra_body: { enable_thinking: false },
        },
        config,
      ),
    ).toThrow("template");
    expect(() =>
      getConversationFromChatCompletionRequest(
        {
          messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
        },
        config,
      ),
    ).toThrow("plain text");
  });
});

test("LFM3 serialized template preserves literal replacement syntax", () => {
  const literal =
    "$& $` $' $$ {system_message} {user_message} {assistant_message} {tool_message} {function_string}";
  const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
  config.conv_template = lfm3Conversation;
  const conv = getConversationFromChatCompletionRequest(
    {
      messages: [
        { role: "system", content: literal },
        { role: "user", content: literal },
        { role: "assistant", content: literal },
        { role: "user", content: literal },
      ],
    },
    config,
    true,
  );
  conv.appendReplyHeader(Role.assistant);
  expect(conv.getPromptArray().join("")).toBe(
    `<|im_start|>system\n${literal}<|im_end|>\n` +
      `<|im_start|>user\n${literal}<|im_end|>\n` +
      `<|im_start|>assistant\n<think></think>${literal}<|im_end|>\n` +
      `<|im_start|>user\n${literal}<|im_end|>\n` +
      "<|im_start|>assistant\n<think>",
  );
});

test.each(["legacy", "artifact"])(
  "renders literal prompt text in the %s path",
  (path) => {
    const config = JSON.parse(qwen3ChatConfigJSONString) as ChatConfig;
    const conversation = getConversation({
      ...config.conv_template,
      system_template: "S[{system_message}]",
      roles: { user: "U", assistant: "A", tool: "T" },
      role_templates: {
        user: "{function_string}[{user_message}]{function_string}",
        tool: "{tool_message}",
      },
      role_content_sep: ":",
      role_empty_sep: ":",
      seps: ["|"],
    });
    const literal = "$$ $& $' $\u0060 $1 {function_string}";
    conversation.override_system_message = literal;
    conversation.use_function_calling = true;
    conversation.function_string = "tools " + literal;
    conversation.appendMessage(Role.user, literal);
    conversation.appendMessage(Role.tool, literal);
    conversation.appendReplyHeader(Role.assistant);
    const prompt =
      path === "legacy"
        ? conversation.getPromptArray()
        : conversation.getArtifactPromptSegments();
    expect(prompt.join("")).toBe(
      "S[" +
        literal +
        "]U:tools " +
        literal +
        "[" +
        literal +
        "]|T:" +
        literal +
        "|A:",
    );
  },
);
