import {
  ChatOptions,
  ConvTemplateConfig,
  ModelRecord,
  ModelType,
} from "../src/config";
import {
  ModelNotLoadedError,
  PrefillChunkSizeSmallerThanImageError,
  SpecifiedModelNotFoundError,
  UnclearModelToUseError,
} from "../src/error";
import {
  cleanModelUrl,
  CustomLock,
  getModelIdToUse,
  getChunkedPrefillInputData,
  getTopProbs,
  planImageResize,
} from "../src/support";
import {
  areChatOptionsEqual,
  areChatOptionsListEqual,
  areModelRecordsEqual,
} from "../src/utils";
import { MLCEngine } from "../src/engine";
import { ChatCompletionContentPartImage } from "../src/openai_api_protocols";
import { test, expect, describe } from "@jest/globals";

describe("Check getTopLogprobs correctness", () => {
  test("Correctness test 1", () => {
    const logitsOnCPUArray = new Float32Array([
      0.05, 0.15, 0.3, 0.16, 0.04, 0.2, 0.1,
    ]);
    const actual = getTopProbs(3, logitsOnCPUArray);
    const expected: Array<[number, number]> = [
      [2, 0.3],
      [5, 0.2],
      [3, 0.16],
    ];
    expect(actual.length).toBe(expected.length);
    for (let i = 0; i < actual.length; i++) {
      expect(actual[i][0]).toBe(expected[i][0]);
      expect(actual[i][1]).toBeCloseTo(expected[i][1], 4);
    }
  });

  test("Zero top_logprobs", () => {
    const logitsOnCPUArray = new Float32Array([
      0.05, 0.15, 0.3, 0.16, 0.04, 0.2, 0.1,
    ]);
    const topLogProbs = getTopProbs(0, logitsOnCPUArray);
    expect(topLogProbs).toEqual([]);
  });
});

describe("Test clean model URL", () => {
  test("Input does not have branch or trailing /", () => {
    const input = "https://huggingface.co/mlc-ai/model";
    const output = cleanModelUrl(input);
    const expected = "https://huggingface.co/mlc-ai/model/resolve/main/";
    expect(output).toEqual(expected);
  });

  test("Input does not have branch but has trailing /", () => {
    const input = "https://huggingface.co/mlc-ai/model/";
    const output = cleanModelUrl(input);
    const expected = "https://huggingface.co/mlc-ai/model/resolve/main/";
    expect(output).toEqual(expected);
  });

  test("Input has branch but does not have trailing /", () => {
    const input = "https://huggingface.co/mlc-ai/model/resolve/main";
    const output = cleanModelUrl(input);
    const expected = "https://huggingface.co/mlc-ai/model/resolve/main/";
    expect(output).toEqual(expected);
  });

  test("Input has branch and trailing /", () => {
    const input = "https://huggingface.co/mlc-ai/model/resolve/main/";
    const output = cleanModelUrl(input);
    const expected = "https://huggingface.co/mlc-ai/model/resolve/main/";
    expect(output).toEqual(expected);
  });
});

describe("Test getModelIdToUse", () => {
  test("Specified model not found", () => {
    const loadedModelIds = ["a", "b", "c"];
    const requestModel = "d";
    const requestName = "ChatCompletionRequest";
    expect(() => {
      getModelIdToUse(loadedModelIds, requestModel, requestName);
    }).toThrow(
      new SpecifiedModelNotFoundError(
        loadedModelIds,
        requestModel,
        requestName,
      ),
    );
  });

  test("No model loaded", () => {
    const loadedModelIds: string[] = [];
    const requestModel = "d";
    const requestName = "ChatCompletionRequest";
    expect(() => {
      getModelIdToUse(loadedModelIds, requestModel, requestName);
    }).toThrow(new ModelNotLoadedError(requestName));
  });

  test("Unclear what model to use, undefined", () => {
    const loadedModelIds = ["a", "b", "c"];
    const requestModel = undefined;
    const requestName = "ChatCompletionRequest";
    expect(() => {
      getModelIdToUse(loadedModelIds, requestModel, requestName);
    }).toThrow(new UnclearModelToUseError(loadedModelIds, requestName));
  });

  test("Unclear what model to use, null", () => {
    const loadedModelIds = ["a", "b", "c"];
    const requestModel = null;
    const requestName = "ChatCompletionRequest";
    expect(() => {
      getModelIdToUse(loadedModelIds, requestModel, requestName);
    }).toThrow(new UnclearModelToUseError(loadedModelIds, requestName));
  });

  test("Valid config, unspecified request model", () => {
    const loadedModelIds = ["a"];
    const requestModel = null;
    const requestName = "ChatCompletionRequest";
    const selectedModelId = getModelIdToUse(
      loadedModelIds,
      requestModel,
      requestName,
    );
    expect(selectedModelId).toEqual("a");
  });

  test("Valid config, specified request model", () => {
    const loadedModelIds = ["a"];
    const requestModel = "a";
    const requestName = "ChatCompletionRequest";
    const selectedModelId = getModelIdToUse(
      loadedModelIds,
      requestModel,
      requestName,
    );
    expect(selectedModelId).toEqual("a");
  });

  test("Valid config, specified request model, multi models loaded", () => {
    const loadedModelIds = ["a", "b", "c"];
    const requestModel = "c";
    const requestName = "ChatCompletionRequest";
    const selectedModelId = getModelIdToUse(
      loadedModelIds,
      requestModel,
      requestName,
    );
    expect(selectedModelId).toEqual("c");
  });

  // Cannot test MLCEngine.getLLMStates E2E because `instanceof LLMChatPipeline` would not pass
  // with dummy pipeline variables
  test("E2E test with MLCEngine not loading a model for APIs", () => {
    const engine = new MLCEngine();
    expect(async () => {
      await engine.chatCompletion({
        messages: [{ role: "user", content: "hi" }],
      });
    }).rejects.toThrow(new ModelNotLoadedError("ChatCompletionRequest"));
    expect(async () => {
      await engine.getMessage();
    }).rejects.toThrow(new ModelNotLoadedError("getMessage"));

    // resetChat should not throw error because it is allowed to resetChat before pipeline
    // established, as a no-op
    expect(async () => {
      await engine.resetChat();
    }).not.toThrow(new ModelNotLoadedError("resetChat"));
  });

  test("E2E test with MLCEngine with two models without specifying a model", () => {
    const engine = new MLCEngine() as any;
    engine.loadedModelIdToPipeline = new Map<string, any>();
    engine.loadedModelIdToPipeline.set("model1", "dummyLLMChatPipeline");
    engine.loadedModelIdToPipeline.set("model2", "dummyLLMChatPipeline");
    const loadedModelIds = ["model1", "model2"];

    expect(async () => {
      await engine.chatCompletion({
        messages: [{ role: "user", content: "hi" }],
      });
    }).rejects.toThrow(
      new UnclearModelToUseError(loadedModelIds, "ChatCompletionRequest"),
    );
    expect(async () => {
      await engine.getMessage();
    }).rejects.toThrow(
      new UnclearModelToUseError(loadedModelIds, "getMessage"),
    );
    expect(async () => {
      await engine.resetChat();
    }).rejects.toThrow(new UnclearModelToUseError(loadedModelIds, "resetChat"));
  });

  test("E2E test with MLCEngine with two models specifying wrong model", () => {
    const engine = new MLCEngine() as any;
    engine.loadedModelIdToPipeline = new Map<string, any>();
    engine.loadedModelIdToPipeline.set("model1", "dummyLLMChatPipeline");
    engine.loadedModelIdToPipeline.set("model2", "dummyLLMChatPipeline");
    const loadedModelIds = ["model1", "model2"];
    const requestedModelId = "model3";

    expect(async () => {
      await engine.chatCompletion({
        messages: [{ role: "user", content: "hi" }],
        model: requestedModelId,
      });
    }).rejects.toThrow(
      new SpecifiedModelNotFoundError(
        loadedModelIds,
        requestedModelId,
        "ChatCompletionRequest",
      ),
    );
    expect(async () => {
      await engine.getMessage(requestedModelId);
    }).rejects.toThrow(
      new SpecifiedModelNotFoundError(
        loadedModelIds,
        requestedModelId,
        "getMessage",
      ),
    );
    expect(async () => {
      await engine.runtimeStatsText(requestedModelId);
    }).rejects.toThrow(
      new SpecifiedModelNotFoundError(
        loadedModelIds,
        requestedModelId,
        "runtimeStatsText",
      ),
    );

    // resetChat should not throw error because it is allowed to resetChat before pipeline
    // established, as a no-op
    expect(async () => {
      await engine.resetChat(false, requestedModelId);
    }).not.toThrow(
      new SpecifiedModelNotFoundError(
        loadedModelIds,
        requestedModelId,
        "resetChat",
      ),
    );
  });
});

describe("Test areChatOptionsListEqual", () => {
  const dummyChatOpts1: ChatOptions = { tokenizer_files: ["a", "b"] };
  const dummyChatOpts2: ChatOptions = {};
  const dummyChatOpts3: ChatOptions = { tokenizer_files: ["a", "b"] };
  const dummyChatOpts4: ChatOptions = {
    tokenizer_files: ["a", "b"],
    top_p: 0.5,
  };

  test("Two undefined", () => {
    const options1: ChatOptions[] | undefined = undefined;
    const options2: ChatOptions[] | undefined = undefined;
    expect(areChatOptionsListEqual(options1, options2)).toEqual(true);
  });

  test("One undefined", () => {
    const options1: ChatOptions[] | undefined = [dummyChatOpts1];
    const options2: ChatOptions[] | undefined = undefined;
    expect(areChatOptionsListEqual(options1, options2)).toEqual(false);
  });

  test("Both defined, not equal", () => {
    const options1: ChatOptions[] | undefined = [dummyChatOpts1];
    const options2: ChatOptions[] | undefined = [dummyChatOpts2];
    expect(areChatOptionsListEqual(options1, options2)).toEqual(false);
  });

  test("Different size", () => {
    const options1: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts3,
    ];
    const options2: ChatOptions[] | undefined = [dummyChatOpts2];
    expect(areChatOptionsListEqual(options1, options2)).toEqual(false);
  });

  test("Same size, not equal 1", () => {
    const options1: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts3,
    ];
    const options2: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts2,
    ];
    expect(areChatOptionsListEqual(options1, options2)).toEqual(false);
  });

  test("Same size, not equal 2", () => {
    const options1: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts3,
    ];
    const options2: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts4,
    ];
    expect(areChatOptionsListEqual(options1, options2)).toEqual(false);
  });

  test("Same size, equal", () => {
    const options1: ChatOptions[] | undefined = [
      dummyChatOpts1,
      dummyChatOpts3,
    ];
    const options2: ChatOptions[] | undefined = [
      dummyChatOpts3,
      dummyChatOpts1,
    ];
    expect(areChatOptionsListEqual(options1, options2)).toEqual(true);
  });

  test("Detects differences in extended ChatConfig fields", () => {
    expect(
      areChatOptionsEqual(
        { context_window_size: 4096 },
        { context_window_size: 8192 },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        { sliding_window_size: 1024 },
        { sliding_window_size: 2048 },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        { attention_sink_size: 4 },
        { attention_sink_size: 8 },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual({ max_history_size: 16 }, { max_history_size: 32 }),
    ).toBe(false);
    expect(
      areChatOptionsEqual({ warmup_on_load: true }, { warmup_on_load: false }),
    ).toBe(false);
    expect(
      areChatOptionsEqual({ vocab_size: 32000 }, { vocab_size: 128000 }),
    ).toBe(false);
    expect(
      areChatOptionsEqual({ model_type: "llama" }, { model_type: "qwen2" }),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        { token_table_postproc_method: "byte_fallback" },
        { token_table_postproc_method: "raw" },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        {
          tokenizer_info: {
            token_postproc_method: "byte_fallback",
            prepend_space_in_encode: false,
            strip_space_in_decode: false,
          },
        },
        {
          tokenizer_info: {
            token_postproc_method: "byte_fallback",
            prepend_space_in_encode: true,
            strip_space_in_decode: false,
          },
        },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        { model_config: { mm_tokens_per_image: 256 } },
        { model_config: { mm_tokens_per_image: 576 } },
      ),
    ).toBe(false);
    expect(
      areChatOptionsEqual(
        { model_config: { tags: ["a"] } },
        { model_config: { tags: { 0: "a" } } },
      ),
    ).toBe(false);
  });

  test("Compares conv_template structurally", () => {
    const template1: ConvTemplateConfig = {
      system_template: "{system_message}",
      system_message: "You are helpful.",
      roles: { user: "USER", assistant: "ASSISTANT", tool: "TOOL" },
      seps: ["\n"],
      stop_str: ["</s>"],
      stop_token_ids: [2],
    };
    const template2: ConvTemplateConfig = {
      system_template: "{system_message}",
      system_message: "You are helpful.",
      roles: { user: "USER", assistant: "ASSISTANT", tool: "TOOL" },
      seps: ["\n"],
      stop_str: ["</s>"],
      stop_token_ids: [2],
    };
    const template3: ConvTemplateConfig = {
      ...template2,
      stop_token_ids: [2, 3],
    };

    expect(
      areChatOptionsEqual(
        { conv_template: template1 },
        { conv_template: template2 },
      ),
    ).toBe(true);
    expect(
      areChatOptionsEqual(
        { conv_template: template1 },
        { conv_template: template3 },
      ),
    ).toBe(false);
  });
});

describe("Test areModelRecordsEqual", () => {
  const baseRecord: ModelRecord = {
    model: "https://example.com/model",
    model_id: "example-model",
    model_lib: "https://example.com/model.wasm",
    required_features: ["shader-f16"],
    model_type: ModelType.LLM,
    overrides: { context_window_size: 4096 },
    integrity: { config: "sha256-abc" },
  };

  test("Equal records with nested fields", () => {
    const clone: ModelRecord = {
      ...baseRecord,
      required_features: ["shader-f16"],
      overrides: { context_window_size: 4096 },
      integrity: { config: "sha256-abc" },
    };
    expect(areModelRecordsEqual(baseRecord, clone)).toBe(true);
  });

  test("Detects differences in overrides, model_type, and integrity", () => {
    expect(
      areModelRecordsEqual(baseRecord, {
        ...baseRecord,
        overrides: { context_window_size: 8192 },
      }),
    ).toBe(false);
    expect(
      areModelRecordsEqual(baseRecord, {
        ...baseRecord,
        model_type: ModelType.VLM,
      }),
    ).toBe(false);
    expect(
      areModelRecordsEqual(baseRecord, {
        ...baseRecord,
        integrity: { config: "sha256-xyz" },
      }),
    ).toBe(false);
  });
});

describe("Test getChunkedPrefillInputData", () => {
  const rangeArr = (start: number, end: number) =>
    Array.from({ length: end - start }, (v, k) => k + start);
  type ImageURL = ChatCompletionContentPartImage.ImageURL;
  const prefillChunkSize = 2048;
  const image1 = { url: "url1" } as ImageURL;
  const image2 = { url: "url2" } as ImageURL;
  const getImageEmbedSize = () => 1921;

  test("With image data", async () => {
    const inputData = [
      rangeArr(0, 200),
      image1, // 1921 size
      rangeArr(0, 10),
    ];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [[rangeArr(0, 200)], [image1, rangeArr(0, 10)]];
    const expectedChunkLens = [200, 1931];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Single image data", async () => {
    const inputData = [image1];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [[image1]];
    const expectedChunkLens = [1921];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Two images", async () => {
    const inputData = [image1, image2];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [[image1], [image2]];
    const expectedChunkLens = [1921, 1921];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Single token array that needs to be chunked", async () => {
    const inputData = [rangeArr(0, 4097)];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [
      [rangeArr(0, 2048)],
      [rangeArr(2048, 4096)],
      [rangeArr(4096, 4097)],
    ];
    const expectedChunkLens = [2048, 2048, 1];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Single token array that does not need to be chunked", async () => {
    const inputData = [rangeArr(0, 2048)];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [[rangeArr(0, 2048)]];
    const expectedChunkLens = [2048];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Token array that needs to be chunked, grouped with others", async () => {
    const inputData = [
      image1, // 1921
      rangeArr(0, 2300),
      image2,
    ];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [
      [image1, rangeArr(0, 127)], // 127 = 2048 - 1921
      [rangeArr(127, 2175)], // 2175 = 127 + 2048
      [rangeArr(2175, 2300), image2],
    ];
    const expectedChunkLens = [2048, 2048, 2046];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Image followed by token that fits just well.", async () => {
    const inputData = [
      image1, // 1921
      rangeArr(0, 127),
      image2,
    ];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getImageEmbedSize,
    );
    const expectedChunks = [[image1, rangeArr(0, 127)], [image2]];
    const expectedChunkLens = [2048, 1921];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });

  test("Throws when image embed size exceeds prefill chunk size", () => {
    const inputData = [image1];
    expect(() =>
      getChunkedPrefillInputData(inputData, 100, () => 1921),
    ).toThrow(PrefillChunkSizeSmallerThanImageError);
  });

  test("Dynamic per-image embed sizes", () => {
    const sizeMap: Record<string, number> = { url1: 500, url2: 1500 };
    const getDynamicSize = (img: ImageURL) => sizeMap[img.url];
    const inputData = [
      rangeArr(0, 100),
      image1, // 500
      rangeArr(0, 50),
      image2, // 1500
    ];
    const chunks = getChunkedPrefillInputData(
      inputData,
      prefillChunkSize,
      getDynamicSize,
    );
    const expectedChunks = [
      [rangeArr(0, 100), image1, rangeArr(0, 50)],
      [image2],
    ];
    const expectedChunkLens = [650, 1500];
    expect(chunks).toEqual([expectedChunks, expectedChunkLens]);
  });
});

// Refers to https://jackpordi.com/posts/locks-in-js-because-why-not
describe("Test CustomLock", () => {
  test("Ensure five +1's give 5 with sleep between read/write", async () => {
    let value = 0;
    const lock = new CustomLock();

    async function addOne() {
      await lock.acquire();
      const readValue = value;
      await new Promise((r) => setTimeout(r, 100));
      value = readValue + 1;
      await lock.release();
    }
    await Promise.all([addOne(), addOne(), addOne(), addOne(), addOne()]);
    expect(value).toEqual(5); // without a lock, most likely less than 5
  });
});

describe("planImageResize", () => {
  test("stretch draws at the target size and keeps the origin", () => {
    expect(
      planImageResize(640, 480, { mode: "stretch", height: 336, width: 336 }),
    ).toEqual({ width: 336, height: 336, left: 0, top: 0 });
  });

  test("center_crop scales until the image covers the target, then centers", () => {
    // 640x480 scales by 336/480 to 448x336, then keeps the middle 336 columns.
    expect(
      planImageResize(640, 480, {
        mode: "center_crop",
        height: 336,
        width: 336,
      }),
    ).toEqual({ width: 448, height: 336, left: 56, top: 0 });
    // A tall image scales by its width and crops rows.
    expect(
      planImageResize(100, 300, { mode: "center_crop", height: 20, width: 10 }),
    ).toEqual({ width: 10, height: 30, left: 0, top: 5 });
    // An odd leftover rounds down, as the reference driver does.
    expect(
      planImageResize(7, 5, { mode: "center_crop", height: 5, width: 4 }),
    ).toEqual({ width: 7, height: 5, left: 1, top: 0 });
    // The target size is the identity.
    expect(
      planImageResize(336, 336, {
        mode: "center_crop",
        height: 336,
        width: 336,
      }),
    ).toEqual({ width: 336, height: 336, left: 0, top: 0 });
  });
});
