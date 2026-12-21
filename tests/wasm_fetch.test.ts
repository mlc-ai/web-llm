import { jest, describe, test, expect, afterEach } from "@jest/globals";
import { mockChatConfig } from "./helpers/engine_fixture";

jest.mock("@mlc-ai/web-runtime", () => {
  const actual = jest.requireActual<Record<string, unknown>>(
    "@mlc-ai/web-runtime",
  );
  return {
    ...actual,
    createArtifactCache: jest.fn(() => ({
      fetchWithCache: jest.fn(
        async () =>
          new TextEncoder().encode(JSON.stringify(mockChatConfig)).buffer,
      ),
    })),
  };
});

import { MLCEngine } from "../src/engine";

describe("MLCEngine direct WASM fetch", () => {
  const originalFetch = globalThis.fetch;
  const originalLocation = Object.getOwnPropertyDescriptor(
    globalThis,
    "location",
  );

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalLocation) {
      Object.defineProperty(globalThis, "location", originalLocation);
    } else {
      Reflect.deleteProperty(globalThis, "location");
    }
  });

  test.each([
    {
      label: "localhost",
      modelLib: "http://localhost:8080/models/test.wasm",
      expectedUrl: "http://localhost:8080/models/test.wasm",
      status: 404,
      statusText: "Not Found",
    },
    {
      label: "relative same-origin",
      modelLib: "/models/test.wasm",
      expectedUrl: "https://app.example/models/test.wasm",
      status: 502,
      statusText: "Bad Gateway",
    },
  ])(
    "passes reload AbortSignal and checks response.ok for $label WASM fetches",
    async ({ modelLib, expectedUrl, status, statusText }) => {
      const fetchMock = jest.fn<
        (url: string, init?: RequestInit) => Promise<any>
      >(async () => ({
        ok: false,
        status,
        statusText,
        arrayBuffer: jest.fn(async () => new ArrayBuffer(0)),
      }));
      globalThis.fetch = fetchMock as any;
      Object.defineProperty(globalThis, "location", {
        configurable: true,
        value: { origin: "https://app.example" },
      });

      const engine = new MLCEngine({
        appConfig: {
          model_list: [
            {
              model: "https://models.example/test-model",
              model_id: "test-local-wasm",
              model_lib: modelLib,
            },
          ],
        },
      });

      await expect(engine.reload("test-local-wasm")).rejects.toThrow(
        `Failed to fetch model WASM from ${expectedUrl}: ${status} ${statusText}`,
      );
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, init] = fetchMock.mock.calls[0];
      expect(calledUrl).toBe(expectedUrl);
      expect(init?.signal).toBeInstanceOf(AbortSignal);
    },
  );
});
