import "deepeval/vitest";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { LLMTestCase } from "deepeval/test-case";
import { AnswerRelevancyMetric, FaithfulnessMetric } from "deepeval/metrics";
import { askSystemDesignAgent } from "../src/index";

const goldensPath = path.join(__dirname, "goldens.jsonl");
const goldens = fs
    .readFileSync(goldensPath, "utf-8")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line));

describe("System Design Agent RAG Evals", () => {
    for (const golden of goldens) {
        it(`evaluates: ${golden.input}`, async () => {
            const { answer, retrievalContext } = await askSystemDesignAgent(golden.input);

            const testCase = new LLMTestCase({
                input: golden.input,
                actualOutput: answer,
                expectedOutput: golden.expected_output,
                retrievalContext,
            });

            const metrics = [
                new AnswerRelevancyMetric({ threshold: 0.7, model: "gpt-4o-mini", verboseMode: true }),
                new FaithfulnessMetric({ threshold: 0.7, model: "gpt-4o-mini", verboseMode: true }),
            ];

            await expect(testCase).toPass(metrics);
        }, 120_000);
    }
});