import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
export const Weights = require("../model/weights.js");
export const Tokenizer = require("../model/tokenizer.js");
export const Model = require("../model/model.js");

export const Presets = ["the red cat sat . the blue fox ran . the cat is", "the red cat sat . the", "<bos>"];

export const forward = (text) => Model.forward(Weights, Tokenizer.encode(text).ids);
