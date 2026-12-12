import {
  ChatConfig,
  ConvTemplateConfig,
  MessagePlaceholders,
  Role,
} from "./config";
import {
  ChatCompletionContentPart,
  ChatCompletionContentPartImage,
  ChatCompletionContentPartInputAudio,
  ChatCompletionMessageParam,
  ChatCompletionRequest,
} from "./openai_api_protocols/index";
import {
  ContentTypeError,
  FunctionNotFoundError,
  InvalidToolChoiceError,
  MessageOrderError,
  MultipleTextContentError,
  SystemMessageOrderError,
  TextCompletionConversationError,
  TextCompletionConversationExpectsPrompt,
  UnsupportedRoleError,
  UnsupportedToolChoiceTypeError,
  UnsupportedToolTypeError,
} from "./error";

type ImageURL = ChatCompletionContentPartImage.ImageURL;
export type ArtifactPromptSegment =
  | string
  | ChatCompletionContentPartImage
  | ChatCompletionContentPartInputAudio;

function pythonTrim(value: string): string {
  return value.replace(
    // eslint-disable-next-line no-control-regex -- Python also trims U+001C through U+001F.
    /^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu,
    "",
  );
}

const qwen38Instructions = {
  xhigh:
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
  medium: "",
  low: "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
  none: "",
};

/**
 * Helper to keep track of history conversations.
 */
export class Conversation {
  // NOTE: Update `compareConversationObject()` whenever a new state is introduced.
  /** Each message is a tuple of (Role, role_name_str, message), where message can be either a
   *  string or an array of contentPart for possible image input.
   */
  public messages: Array<
    [Role, string, string | Array<ChatCompletionContentPart> | undefined]
  > = [];
  readonly config: ConvTemplateConfig;

  /** Whether the Conversation object is for text completion with no conversation-style formatting */
  public isTextCompletion: boolean;
  /** Used when isTextCompletion is true */
  public prompt: string | undefined;

  public function_string = "";
  public use_function_calling = false;
  public override_system_message?: string = undefined;

  /**
   * Tracks whether the last message is an empty thinking block. Should only
   * be true when we are in the middle of a generation. Will be set to
   * false when the reply is finished with `finishReply()`.
   */
  private isLastMessageEmptyThinkingReplyHeader = false;

  // TODO(tvm-team) confirm and remove
  // private contextWindowStart = 0;

  constructor(config: ConvTemplateConfig, isTextCompletion = false) {
    this.config = config;
    this.isTextCompletion = isTextCompletion;
  }

  private getSystemPrompt(): string {
    let systemMessage =
      this.override_system_message ?? this.config.system_message;
    if (this.config.reasoning_history_style === "qwen3_6") {
      systemMessage = pythonTrim(systemMessage);
      // An explicitly supplied empty system turn is rendered by the HF template.
      if (
        systemMessage === "" &&
        this.override_system_message === undefined &&
        this.config.render_empty_system_message === false
      )
        return "";
      return this.config.system_template.replace(
        MessagePlaceholders.system,
        () => systemMessage,
      );
    }
    if (this.config.reasoning_history_style === "qwen3_8") {
      const effort = this.config.qwen3_8_reasoning_effort ?? "xhigh";
      if (!Object.hasOwn(qwen38Instructions, effort)) {
        throw new Error("Unsupported Qwen3.8 template reasoning effort");
      }
      systemMessage = [qwen38Instructions[effort], pythonTrim(systemMessage)]
        .filter((part) => part !== "")
        .join("\n\n");
      if (systemMessage === "") return "";
      return this.config.system_template.replace(
        MessagePlaceholders.system,
        () => systemMessage,
      );
    }
    if (
      systemMessage === "" &&
      this.config.render_empty_system_message === false
    ) {
      return "";
    }
    if (this.config.reasoning_history_style === "lfm3") {
      return this.config.system_template.replace(
        MessagePlaceholders.system,
        () => systemMessage,
      );
    }
    return this.config.system_template.replace(
      MessagePlaceholders.system,
      systemMessage,
    );
  }

  private getGemma4Prompt(addSystem: boolean, startPos: number): string[] {
    const { roles, seps, role_templates, role_content_sep, role_empty_sep } =
      this.config;
    const header = this.messages.at(-1);
    if (
      header?.[0] !== Role.assistant ||
      header[2] !== undefined ||
      this.messages.at(-2)?.[0] !== Role.user ||
      this.use_function_calling ||
      seps.length === 0
    ) {
      throw new Error(
        "Gemma 4 text chat requires a final user turn and reply header.",
      );
    }
    let result = "";
    if (addSystem) {
      const system = pythonTrim(
        this.override_system_message ?? this.config.system_message,
      );
      if (
        system !== "" ||
        this.override_system_message !== undefined ||
        this.config.render_empty_system_message !== false
      ) {
        result += this.config.system_template.replace(
          MessagePlaceholders.system,
          () => system,
        );
      }
    }
    for (let i = startPos; i < this.messages.length - 1; ++i) {
      const [role, , content] = this.messages[i];
      if (
        (role !== Role.user && role !== Role.assistant) ||
        typeof content !== "string"
      ) {
        throw new Error(
          "Gemma 4 large templates support plain text chat only.",
        );
      }
      const assistant = role === Role.assistant;
      if (
        !assistant ||
        i === startPos ||
        this.messages[i - 1][0] !== Role.assistant
      ) {
        result += roles[role] + (role_content_sep ?? "");
      }
      const text = pythonTrim(
        assistant
          ? content
              .split("<channel|>")
              .map((part) => part.split("<|channel>")[0])
              .join("")
          : content,
      );
      const placeholder = assistant
        ? MessagePlaceholders.assistant
        : MessagePlaceholders.user;
      result += (role_templates?.[role] ?? placeholder).replace(
        placeholder,
        () => text,
      );
      if (
        !assistant ||
        i === this.messages.length - 2 ||
        this.messages[i + 1][0] !== Role.assistant
      ) {
        result += seps[assistant && seps.length === 2 ? 1 : 0];
      }
    }
    return [result + roles.assistant + (role_empty_sep ?? "")];
  }

  // TODO: Consider rewriting this method, a bit messy.
  private getPromptArrayInternal(
    addSystem: boolean,
    startPos: number,
    config?: ChatConfig,
  ): Array<string | Array<string | ImageURL>> {
    if (this.config.reasoning_history_style === "gemma4") {
      return this.getGemma4Prompt(addSystem, startPos);
    }
    if (this.config.seps.length == 0) {
      throw Error("Need seps to work");
    }

    const system_prompt = this.getSystemPrompt();
    const ret: Array<string | Array<string | ImageURL>> =
      addSystem && system_prompt !== "" ? [system_prompt] : [];

    // Process each message in this.messages
    for (let i = startPos; i < this.messages.length; ++i) {
      const item = this.messages[i];
      const role = item[0];
      const role_str = item[1];
      const messageContent = item[2];

      // 1. Message from `appendReplyHeader()`, message is empty; not much processing is needed.
      if (messageContent === undefined) {
        if (i !== this.messages.length - 1) {
          throw new Error(
            "InternalError: Only expect message to be undefined for last " +
              "message for a reply header.",
          );
        }
        // Add ": " if there is no such field. If "", do not add sep
        const empty_sep =
          this.config.role_empty_sep || this.config.role_empty_sep == ""
            ? this.config.role_empty_sep
            : ": ";
        ret.push(role_str + empty_sep);
        continue;
      }

      // 2. Message from `appendEmptyThinkingReplyHeader()`, message is an empty thinking block.
      if (
        this.isLastMessageEmptyThinkingReplyHeader &&
        i === this.messages.length - 1
      ) {
        // TODO(Charlie): content_sep or empty_sep? For Qwen3, both are "\n".
        const content_sep =
          this.config.role_content_sep || this.config.role_content_sep == ""
            ? this.config.role_content_sep
            : ": ";
        ret.push(role_str + content_sep + messageContent);
        continue;
      }

      // 3. Each messageContent consists of one textPart, and >= 0 imageParts, regardless whether
      // it is Array<ChatCompletionContentPart> or text message. So we extract out each.
      let textContentPart = ""; // if no textPart, use an empty string
      const imageContentParts: ImageURL[] = [];
      if (Array.isArray(messageContent)) {
        // 2.1 content is Array<ChatCompletionContentPart>
        // Iterate through the contentParts, get the text and list of images. There should
        // be only a single text. TODO: is it always the case the number of textContentPart <= 1?
        let seenText = false;
        for (let i = 0; i < messageContent.length; i++) {
          const curContentPart = messageContent[i];
          if (curContentPart.type === "text") {
            if (seenText) {
              throw new MultipleTextContentError();
            }
            textContentPart = curContentPart.text;
            seenText = true;
          } else if (curContentPart.type === "image_url") {
            imageContentParts.push(curContentPart.image_url);
          } else {
            throw new Error(
              "Audio content requires a model artifact manifest and cannot use the legacy image prompt path.",
            );
          }
        }
      } else {
        // 2.2 content is just a string
        textContentPart = messageContent;
      }

      // 3. Format textContentPart with role and sep to get message_str and role_prefix
      let message_str;
      let role_prefix;
      if (this.config.role_templates !== undefined) {
        const template = this.config.role_templates[role];
        const placeholder =
          MessagePlaceholders[Role[role] as keyof typeof MessagePlaceholders];
        const style = this.config.reasoning_history_style;
        const preserveTemplateText =
          style === "qwen3_8" || style === "qwen3_6" || style === "lfm3";
        message_str = preserveTemplateText
          ? template?.replace(placeholder, () => textContentPart)
          : template?.replace(placeholder, textContentPart);
        if (this.use_function_calling && this.function_string !== "") {
          message_str = message_str?.replace(
            MessagePlaceholders.function,
            this.function_string,
          );
        }
        if (!preserveTemplateText) {
          message_str = message_str?.replace(MessagePlaceholders.function, "");
        }
      }

      if (message_str == undefined) {
        message_str = textContentPart;
      }
      if (
        this.config.add_role_after_system_message === false &&
        system_prompt != "" &&
        i == 0
      ) {
        role_prefix = "";
      } else {
        // Add ": " if there is no such field. If "", do not add sep
        const content_sep =
          this.config.role_content_sep || this.config.role_content_sep == ""
            ? this.config.role_content_sep
            : ": ";
        role_prefix = role_str + content_sep;
      }

      // 4. Combine everything together
      if (imageContentParts.length === 0) {
        // If no image, just a single string to represent this message
        ret.push(
          role_prefix +
            message_str +
            this.config.seps[i % this.config.seps.length],
        );
      } else {
        // Per-model image layout
        const curMessageList: Array<string | ImageURL> = [role_prefix];
        const modelType = config?.model_type ?? "";
        imageContentParts.forEach((curImage: ImageURL) => {
          if (modelType === "phi3_v") {
            curMessageList.push(curImage);
            curMessageList.push("\n");
          } else {
            curMessageList.push(curImage);
          }
        });
        curMessageList.push(
          message_str + this.config.seps[i % this.config.seps.length],
        );
        ret.push(curMessageList);
      }
    }
    return ret;
  }

  /**
   * Get prompt arrays with the first one as system.
   *
   * It is returned as an array of `string | Array<string | ImageURL>`, where each element of
   * the array represents the formatted message of a role/turn. If the message only contains text,
   * it will be a string that concatenates the role string, message, and separators. If the
   * message contains image(s), it will be an array of string and ImageURL in the order of which
   * they will be prefilled into the model. e.g. it can be something like
   * [
   *   "<|system|>\nSome system prompt\n",
   *   [
   *     "<|user|>\n",
   *     imageURL1,
   *     "\n",
   *     imageURL2,
   *     "\n",
   *     "Some user input<|end|>\n"
   *   ],
   * ]
   *
   * @returns The prompt array.
   */
  getPromptArray(
    config?: ChatConfig,
  ): Array<string | Array<string | ImageURL>> {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("getPromptArray");
    }
    return this.getPromptArrayInternal(true, 0, config);
  }

  /**
   * Get the last round of prompt has not been fed as input.
   *
   * @note This function needs to be used with the assumption that
   *       the caller call appendMessage then appendReplyHeader.
   *
   * @returns The prompt array.
   */
  getPromptArrayLastRound(config?: ChatConfig) {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("getPromptArrayLastRound");
    }
    if (this.messages.length < 3) {
      throw Error("needs to call getPromptArray for the first message");
    }
    return this.getPromptArrayInternal(false, this.messages.length - 2, config);
  }

  private getArtifactPromptSegmentsInternal(
    addSystem: boolean,
    startPos: number,
  ): ArtifactPromptSegment[] {
    if (this.config.reasoning_history_style === "gemma4") {
      return this.getGemma4Prompt(addSystem, startPos);
    }
    if (this.config.seps.length === 0) {
      throw new Error("Need seps to work");
    }

    const systemPrompt = this.getSystemPrompt();
    const result: ArtifactPromptSegment[] =
      addSystem && systemPrompt !== "" ? [systemPrompt] : [];

    for (let index = startPos; index < this.messages.length; ++index) {
      const [role, roleString, content] = this.messages[index];
      if (content === undefined) {
        if (index !== this.messages.length - 1) {
          throw new Error(
            "InternalError: Only the final message may be an unfinished reply header.",
          );
        }
        const emptySeparator = this.config.role_empty_sep ?? ": ";
        result.push(roleString + emptySeparator);
        continue;
      }

      if (
        this.isLastMessageEmptyThinkingReplyHeader &&
        index === this.messages.length - 1
      ) {
        const contentSeparator = this.config.role_content_sep ?? ": ";
        result.push(roleString + contentSeparator + content);
        continue;
      }

      const parts: ChatCompletionContentPart[] =
        typeof content === "string"
          ? [{ type: "text", text: content }]
          : content;
      const textParts = parts.filter(
        (part): part is Extract<ChatCompletionContentPart, { type: "text" }> =>
          part.type === "text",
      );
      if (textParts.length > 1) {
        throw new MultipleTextContentError();
      }
      const text = textParts[0]?.text ?? "";

      // Image and audio parts go inside the role template. Adjacent text is
      // joined so a text-only message tokenizes as it does without a manifest.
      let before = "";
      let after = "";
      const template = this.config.role_templates?.[role];
      if (template !== undefined) {
        const placeholder =
          MessagePlaceholders[Role[role] as keyof typeof MessagePlaceholders];
        const at = template.indexOf(placeholder);
        [before, after] =
          at === -1
            ? [template, ""]
            : [template.slice(0, at), template.slice(at + placeholder.length)];
        // Same replacements as getPromptArray.
        const replacements =
          this.use_function_calling && this.function_string !== ""
            ? [this.function_string, ""]
            : [""];
        const fillFunction = (part: string) => {
          while (
            replacements.length !== 0 &&
            part.includes(MessagePlaceholders.function)
          ) {
            part = part.replace(
              MessagePlaceholders.function,
              replacements.shift()!,
            );
          }
          return part;
        };
        before = fillFunction(before);
        after = fillFunction(after);
      }
      const messageText =
        template === undefined ||
        template.includes(
          MessagePlaceholders[Role[role] as keyof typeof MessagePlaceholders],
        )
          ? text
          : "";

      const omitRole =
        this.config.add_role_after_system_message === false &&
        systemPrompt !== "" &&
        index === 0;
      const rolePrefix = omitRole
        ? ""
        : roleString + (this.config.role_content_sep ?? ": ");

      const message: ArtifactPromptSegment[] = [];
      const addText = (value: string) => {
        if (value === "") {
          return;
        }
        const last = message[message.length - 1];
        if (typeof last === "string") {
          message[message.length - 1] = last + value;
        } else {
          message.push(value);
        }
      };
      addText(rolePrefix + before);
      for (const part of parts) {
        if (part.type === "text") {
          addText(messageText);
        } else {
          message.push(part);
        }
      }
      addText(after + this.config.seps[index % this.config.seps.length]);
      result.push(...message);
    }
    return result;
  }

  /** The prompt as text, image and audio segments, in the order of the content parts. */
  getArtifactPromptSegments(): ArtifactPromptSegment[] {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("getArtifactPromptSegments");
    }
    return this.getArtifactPromptSegmentsInternal(true, 0);
  }

  /** Segments of the latest round, which has not been prefilled yet. */
  getArtifactPromptSegmentsLastRound(): ArtifactPromptSegment[] {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError(
        "getArtifactPromptSegmentsLastRound",
      );
    }
    if (this.messages.length < 3) {
      throw new Error(
        "needs to call getArtifactPromptSegments for the first message",
      );
    }
    return this.getArtifactPromptSegmentsInternal(
      false,
      this.messages.length - 2,
    );
  }

  /**
   * Return prompt in an array for non-conversation text completion.
   */
  getPromptArrayTextCompletion(): Array<string> {
    if (!this.isTextCompletion || this.prompt === undefined) {
      throw new TextCompletionConversationExpectsPrompt();
    }
    return [this.prompt];
  }

  /**
   * Resets all states for this.conversation.
   */
  reset() {
    // Note: Update this whenever we introduce a new state to conversation.
    this.messages = [];
    this.override_system_message = undefined;
    this.function_string = "";
    this.use_function_calling = false;
    this.isTextCompletion = false;
    this.prompt = undefined;
  }

  getStopStr(): string[] {
    // TODO(Charlie): Is this needed?
    // if (this.config.stop_str.length > 0) {
    //   return this.config.stop_str;
    // }
    // return [this.config.seps[this.config.seps.length - 1]];
    return this.config.stop_str;
  }

  getStopTokens() {
    return this.config.stop_token_ids;
  }

  appendMessage(
    role: Role,
    message: string | Array<ChatCompletionContentPart>,
    role_name?: string,
  ) {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("appendMessage");
    }
    if (
      this.messages.length != 0 &&
      this.messages[this.messages.length - 1][2] == undefined
    ) {
      throw Error("Have unfinished reply");
    }
    if (!(role in this.config.roles)) {
      throw Error("Role is not supported: " + role);
    }
    const role_name_str = role_name ? role_name : this.config.roles[role];
    if (
      this.config.reasoning_history_style === "qwen3_8" ||
      this.config.reasoning_history_style === "qwen3_6"
    ) {
      if (typeof message !== "string" || role_name !== undefined) {
        throw new Error(
          "Qwen templates support plain text chat without participant names.",
        );
      }
      if (role !== Role.assistant) message = pythonTrim(message);
    }
    this.messages.push([role, role_name_str, message]);
  }

  appendReplyHeader(role: Role) {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("appendReplyHeader");
    }
    if (!(role in this.config.roles)) {
      throw Error("Role is not supported: " + role);
    }
    this.messages.push([role, this.config.roles[role], undefined]);
  }

  appendEmptyThinkingReplyHeader(role: Role, emptyThinkingBlockStr: string) {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError(
        "appendEmptyThinkingReplyHeader",
      );
    }
    this.isLastMessageEmptyThinkingReplyHeader = true;
    this.messages.push([role, this.config.roles[role], emptyThinkingBlockStr]);
  }

  finishReply(message: string) {
    if (this.isTextCompletion) {
      throw new TextCompletionConversationError("finishReply");
    }
    if (this.messages.length == 0) {
      throw Error("Message error should not be 0");
    }
    if (
      this.messages[this.messages.length - 1][2] !== undefined &&
      // If the last message has an empty thinknig block, last message is expected
      // to be non-empty.
      this.isLastMessageEmptyThinkingReplyHeader === false
    ) {
      throw Error("Already assigned");
    }
    this.messages[this.messages.length - 1][2] = message;
    this.isLastMessageEmptyThinkingReplyHeader = false;
  }
}

export function getConversation(
  conv_template: ConvTemplateConfig,
  conv_config?: Partial<ConvTemplateConfig>,
  isTextCompletion = false,
): Conversation {
  return new Conversation(
    { ...conv_template, ...conv_config },
    isTextCompletion,
  );
}

/**
 * Compare the states of two conversation instances. Equality is defined as their getPromptArray()
 * should return the exact same things, which is determined by fields: messages, function_string,
 * use_function_calling, and override_system_message.
 *
 * @returns True if `convA` equals to `convB`
 * @note We assume convA and convB has the same `this.config`.
 */
export function compareConversationObject(
  convA: Conversation,
  convB: Conversation,
): boolean {
  // Rebuild history for templates that rewrite previously generated reasoning.
  if (
    convA.config.reasoning_history_style === "gemma4" ||
    convB.config.reasoning_history_style === "gemma4" ||
    convA.config.reasoning_history_style === "lfm3" ||
    convB.config.reasoning_history_style === "lfm3"
  ) {
    return false;
  }

  // NOTE: Update this function whenever a new state is introduced to `Conversation`.
  // Qwen3.8 history uses structured reasoning, which is not represented by the
  // raw generated reply cached here. Rebuild from caller history each request.
  if (
    convA.config.reasoning_history_style === "qwen3_8" ||
    convB.config.reasoning_history_style === "qwen3_8" ||
    convA.config.reasoning_history_style === "qwen3_6" ||
    convB.config.reasoning_history_style === "qwen3_6"
  )
    return false;
  // Check the easy ones first
  if (
    convA.function_string !== convB.function_string ||
    convA.use_function_calling !== convB.use_function_calling ||
    convA.override_system_message !== convB.override_system_message ||
    convA.messages.length !== convB.messages.length ||
    convA.isTextCompletion !== convB.isTextCompletion
  ) {
    return false;
  }

  // Then check message
  if (convA.messages.length === 0 && convB.messages.length === 0) {
    // both are empty
    return true;
  }
  if (convA.messages.length !== convB.messages.length) {
    // different number of messages
    return false;
  }

  const msgLen = convA.messages.length;
  const msgEntryLen = convA.messages[0].length; // always 3 for now
  for (let i = 0; i < msgLen; i++) {
    for (let j = 0; j < msgEntryLen; j++) {
      const entryA = convA.messages[i][j];
      const entryB = convB.messages[i][j];
      if (typeof entryA === "string" && typeof entryB === "string") {
        // Case 1: both are strings
        if (convA.messages[i][j] !== convB.messages[i][j]) {
          return false;
        }
      } else if (entryA === undefined && entryB === undefined) {
        // Case 2: both undefined
        continue;
      } else if (Array.isArray(entryA) && Array.isArray(entryB)) {
        // Case 3: both are ChatCompletionContentPart[]
        if (entryA.length !== entryB.length) {
          return false;
        }
        const numContentParts = entryA.length;
        for (let k = 0; k < numContentParts; k++) {
          const entryA_k = entryA[k];
          const entryB_k = entryB[k];
          if (entryA_k.type === "text" && entryB_k.type === "text") {
            // Case 3.1: both are text
            if (entryA_k.text !== entryB_k.text) {
              return false;
            }
          } else if (
            entryA_k.type === "image_url" &&
            entryB_k.type === "image_url"
          ) {
            // Case 3.2: both are image_url
            if (
              entryA_k.image_url.url !== entryB_k.image_url.url ||
              entryA_k.image_url.detail !== entryB_k.image_url.detail
            ) {
              return false;
            }
          } else if (
            entryA_k.type === "input_audio" &&
            entryB_k.type === "input_audio"
          ) {
            const audioA = entryA_k.input_audio;
            const audioB = entryB_k.input_audio;
            if (audioA.format !== audioB.format) {
              return false;
            }
            if (audioA.format === "wav" && audioB.format === "wav") {
              if (audioA.data !== audioB.data) {
                return false;
              }
            } else if (
              audioA.format === "pcm_f32" &&
              audioB.format === "pcm_f32"
            ) {
              if (
                audioA.sample_rate !== audioB.sample_rate ||
                audioA.data.length !== audioB.data.length
              ) {
                return false;
              }
              for (let sample = 0; sample < audioA.data.length; ++sample) {
                if (audioA.data[sample] !== audioB.data[sample]) {
                  return false;
                }
              }
            } else {
              return false;
            }
          } else {
            // Case 3.3: of different type
            return false;
          }
        }
      } else {
        // Case 4: two entries are of different types
        return false;
      }
    }
  }
  return true;
}

/**
 * Get a new Conversation object based on the chat completion request.
 *
 * @param request The incoming ChatCompletionRequest
 * @param includeLastMsg Include last message, by default is false. Set to true for testing only.
 * @note By default, `request.messages[-1]` is not included as it would be treated as a normal
 * input to `prefill()`.
 */
export function getConversationFromChatCompletionRequest(
  request: ChatCompletionRequest,
  config: ChatConfig,
  includeLastMsg = false,
): Conversation {
  // 0. Instantiate a new Conversation object
  const conversation = getConversation(
    config.conv_template,
    config.conv_config,
  );

  const isQwen38 = conversation.config.reasoning_history_style === "qwen3_8";
  const isQwen36 = conversation.config.reasoning_history_style === "qwen3_6";
  if (isQwen38 || isQwen36) {
    const raw = request as unknown as Record<string, unknown>;
    const extra = request.extra_body as Record<string, unknown> | undefined;
    if (extra != null && (typeof extra !== "object" || Array.isArray(extra))) {
      throw new Error("Qwen template extra_body must be an object or null.");
    }
    if (
      ["enable_thinking", "reasoning_effort", "preserve_thinking"].some(
        (key) =>
          Object.hasOwn(raw, key) ||
          (extra != null && Object.hasOwn(extra, key)),
      )
    ) {
      throw new Error(
        "Qwen uses static templates to select thinking and reasoning effort.",
      );
    }
    if (
      request.tools != null ||
      request.tool_choice != null ||
      request.messages.at(-1)?.role !== "user" ||
      request.messages.some((message, index) => {
        const m = message as unknown as Record<string, unknown>;
        return (
          typeof message.content !== "string" ||
          !(
            message.role === "user" ||
            message.role === "assistant" ||
            (index === 0 && message.role === "system")
          ) ||
          Object.hasOwn(m, "name") ||
          Object.hasOwn(m, "tool_calls") ||
          Object.hasOwn(m, "tool_call_id") ||
          (Object.hasOwn(m, "reasoning_content") &&
            (message.role !== "assistant" ||
              typeof m.reasoning_content !== "string")) ||
          (message.role === "user" &&
            pythonTrim(message.content).startsWith("<tool_response>") &&
            pythonTrim(message.content).endsWith("</tool_response>"))
        );
      })
    ) {
      throw new Error(
        "Qwen templates support plain text chat ending in a user message, without tools or names.",
      );
    }
  }
  if (conversation.config.reasoning_history_style === "gemma4") {
    if (
      request.tools != null ||
      (request.tool_choice != null && request.tool_choice !== "auto") ||
      request.extra_body?.enable_thinking != null ||
      request.messages.at(-1)?.role !== "user" ||
      request.messages.some(
        (message) =>
          typeof message.content !== "string" ||
          message.role === "tool" ||
          ("tool_calls" in message && message.tool_calls != null),
      )
    ) {
      throw new Error(
        "Gemma 4 large templates support plain text chat and use a static thinking mode.",
      );
    }
  }
  const isLfm3 = conversation.config.reasoning_history_style === "lfm3";
  if (isLfm3) {
    if (request.extra_body?.enable_thinking != null) {
      throw new Error(
        "LFM3 uses the lfm3 or lfm3_nothink template to select thinking mode.",
      );
    }
    if (
      request.tools != null ||
      request.messages.at(-1)?.role !== "user" ||
      request.messages.some(
        (message, index) =>
          typeof message.content !== "string" ||
          !(
            message.role === "user" ||
            message.role === "assistant" ||
            (index === 0 && message.role === "system")
          ) ||
          ("name" in message && message.name != null) ||
          ("tool_calls" in message && message.tool_calls != null),
      )
    ) {
      throw new Error(
        "LFM3 supports plain text chat ending in a user message.",
      );
    }
  }

  // 1. Populate function-calling-related fields
  // TODO: either remove these or support gorilla-like function calling models.
  // These commented code was used to support gorilla, but we could not use grammar to
  // guarantee its output, nor make it conform to OpenAI's function calling output. Kept for now.
  // const functionCallUsage = this.getFunctionCallUsage(request);
  // conversation.function_string = functionCallUsage;
  // conversation.use_function_calling = functionCallUsage !== "";

  // 2. Populate conversation.messages
  const input = request.messages;
  const lastId = input.length - 1;
  if (input[lastId].role !== "user" && input[lastId].role !== "tool") {
    throw new MessageOrderError(
      "The last message should be from the `user` or `tool`.",
    );
  }
  const iterEnd = includeLastMsg ? input.length : input.length - 1;
  for (let i = 0; i < iterEnd; i++) {
    const message: ChatCompletionMessageParam = input[i];
    if (message.role === "system") {
      if (i !== 0) {
        throw new SystemMessageOrderError();
      }
      conversation.override_system_message = message.content;
    } else if (message.role === "user") {
      conversation.appendMessage(Role.user, message.content, message.name);
    } else if (message.role === "assistant") {
      if (typeof message.content !== "string") {
        throw new ContentTypeError(message.role + "'s message");
      }
      let content = message.content;
      if (isQwen38) {
        content =
          "<think>\n" +
          pythonTrim(message.reasoning_content ?? "") +
          "\n</think>\n\n" +
          pythonTrim(content);
      }
      if (isQwen36) {
        content = pythonTrim(content);
        if (
          message.reasoning_content === undefined &&
          content.includes("</think>")
        ) {
          content = content
            .slice(content.lastIndexOf("</think>") + "</think>".length)
            .replace(/^\n+/, "");
        }
      }
      if (isLfm3) {
        const close = content.lastIndexOf("</think>");
        if (close !== -1) {
          content = pythonTrim(content.slice(close + "</think>".length));
        }
        content = "<think></think>" + content;
      }
      conversation.appendMessage(Role.assistant, content, message.name);
    } else if (message.role === "tool") {
      conversation.appendMessage(Role.tool, message.content);
    } else {
      // Use `["role"]` instead of `.role` to suppress "Property does not exist on type 'never'"
      throw new UnsupportedRoleError(message["role"]);
    }
  }
  return conversation;
}

/**
 * Returns the function string based on the request.tools and request.tool_choice, raises erros if
 * encounter invalid request.
 *
 * @param request The chatCompletionRequest we are about to prefill for.
 * @returns The string used to set Conversation.function_string
 */
export function getFunctionCallUsage(request: ChatCompletionRequest): string {
  if (
    request.tools == undefined ||
    (typeof request.tool_choice == "string" && request.tool_choice == "none")
  ) {
    return "";
  }
  if (
    typeof request.tool_choice == "string" &&
    request.tool_choice !== "auto"
  ) {
    throw new InvalidToolChoiceError(request.tool_choice);
  }
  if (
    typeof request.tool_choice !== "string" &&
    request.tool_choice?.type !== "function"
  ) {
    throw new UnsupportedToolChoiceTypeError();
  }

  const singleFunctionToCall =
    typeof request.tool_choice !== "string" &&
    request.tool_choice?.function?.name;
  if (singleFunctionToCall) {
    for (const f of request.tools) {
      if (singleFunctionToCall == f.function.name) {
        return JSON.stringify([f.function]);
      }
    }
    throw new FunctionNotFoundError(singleFunctionToCall);
  }

  const function_list = [];
  for (const f of request.tools) {
    if (f.type !== "function") {
      throw new UnsupportedToolTypeError();
    }
    function_list.push(f.function);
  }
  return JSON.stringify(function_list);
}
