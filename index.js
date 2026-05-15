import "dotenv/config";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { ChatOpenAI } from "@langchain/openai";
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";
import { ToolMessage, AIMessage } from "@langchain/core/messages";

// ─── LLM ──────────────────────────────────────────────────────────────────────

const llm = new ChatOpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  modelName: "gpt-4o",
});

// ─── Tools ────────────────────────────────────────────────────────────────────
// Each tool is a function the LLM can decide to call.
// `tool()` wraps a function with a name, description, and Zod schema.
// The schema tells the LLM exactly what arguments to pass.

const multiply = tool(
  async ({ a, b }) => {
    console.log(`   🔧 multiply(${a}, ${b})`);
    return String(a * b);
  },
  {
    name: "multiply",
    description: "Multiply two numbers together. Use when asked to multiply or find a product.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const add = tool(
  async ({ a, b }) => {
    console.log(`   🔧 add(${a}, ${b})`);
    return String(a + b);
  },
  {
    name: "add",
    description: "Add two numbers together. Use when asked to add or find a sum.",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const divide = tool(
  async ({ a, b }) => {
    console.log(`   🔧 divide(${a}, ${b})`);
    if (b === 0) return "Error: Cannot divide by zero";
    return String(a / b);
  },
  {
    name: "divide",
    description: "Divide the first number by the second. Use when asked to divide or find a quotient.",
    schema: z.object({
      a: z.number().describe("numerator — the number being divided"),
      b: z.number().describe("denominator — the number to divide by"),
    }),
  }
);

const toolsList = [multiply, add, divide];

// Quick lookup: { "multiply": multiplyTool, "add": addTool, ... }
const toolByName = Object.fromEntries(toolsList.map((t) => [t.name, t]));

// Bind tools to the LLM so it knows they exist and can call them
const llmWithTools = llm.bindTools(toolsList);

async function llmCall(state) {
  console.log("\n🤖 LLM thinking...");
  const response = await llmWithTools.invoke(state.messages);
  // Returning { messages: [response] } APPENDS to the state's messages array
  return { messages: [response] };
}


async function toolsNode(state) {
  const lastMessage = state.messages.at(-1); // The AIMessage with tool_calls
  const results = [];

  for (const toolCall of lastMessage.tool_calls) {
    console.log(`\n⚙️  Executing tool: ${toolCall.name}`);
    const toolFn = toolByName[toolCall.name];

    if (!toolFn) {
      results.push(
        new ToolMessage({
          tool_call_id: toolCall.id,
          content: `Error: Tool "${toolCall.name}" not found.`,
        })
      );
      continue;
    }

    const result = await toolFn.invoke(toolCall.args);

    results.push(
      new ToolMessage({
        tool_call_id: toolCall.id, // Must match the AIMessage's tool_call id
        content: String(result),
      })
    );
  }

  return { messages: results };
}

// ─── Routing Logic ────────────────────────────────────────────────────────────


function shouldContinue(state) {
  const lastMessage = state.messages.at(-1);
  const hasTool = lastMessage?.tool_calls?.length > 0;
  console.log(hasTool ? "\n🔀 Route → tools" : "\n🔀 Route → END");
  return hasTool ? "tools" : "__end__";
}

// ─── Build the Graph ──────────────────────────────────────────────────────────

const graph = new StateGraph(MessagesAnnotation)
  // Register nodes
  .addNode("llmCall", llmCall)
  .addNode("tools", toolsNode)

  // Entry point: always start at llmCall
  .addEdge("__start__", "llmCall")

  // After llmCall: route conditionally
  .addConditionalEdges("llmCall", shouldContinue)

  // After tools: always go back to llmCall (the ReAct loop)
  .addEdge("tools", "llmCall")

  .compile();

// ─── Run ──────────────────────────────────────────────────────────────────────

async function run(userMessage) {
  console.log("━".repeat(50));
  console.log(`📝 Question: ${userMessage}`);
  console.log("━".repeat(50));

  const result = await graph.invoke({
    messages: [{ role: "user", content: userMessage }],
  });

  const finalMessage = result.messages.at(-1);
  console.log(`\n✅ Answer: ${finalMessage.content}\n`);
  return finalMessage.content;
}

// ─── Test Cases ───────────────────────────────────────────────────────────────

await run("What is 3 multiplied by 4?");
await run("Add 15 and 27, then divide the result by 6.");
await run("What is (100 + 50) * 2 / 5?");