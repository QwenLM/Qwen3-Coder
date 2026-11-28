
# McEval: Massively Multilingual Code Evaluation
Repository for paper "McEval: Massively Multilingual Code Evaluation"



## Data
<div align="center">

| **Dataset** |  **Download** |
| :------------: | :------------: |
| McEval Evaluation Dataset  | [🤗 HuggingFace](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/McEval)   |
| McEval-Instruct  | [🤗 HuggingFace](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/McEval-Instruct)    |

</div>


## Usage


### Environment

Runtime environments for different programming languages could be found in [Environments](https://github.com/MCEVAL/McEval/blob/09dec129dd5756447227239b3e5b47e543c2e0fd/assets/eval_env.png)

We recommend using Docker for evaluation, we have created a Docker image with all the necessary environments pre-installed.

<!-- Docker images will be released soon. -->
Directly pull the image from Docker Hub or Aliyun Docker Hub:


```bash 
# Docker hub:
docker pull multilingualnlp/mceval

# Aliyun docker hub:
docker pull registry.cn-hangzhou.aliyuncs.com/mceval/mceval:v1

docker run -it -d --restart=always --name mceval_dev --workdir  / <image-name>  /bin/bash
docker attach mceval_dev
``` 

### Inference
The PyTorch and vLLM inference scripts are in the [upstream McEval repository](https://github.com/MCEVAL/McEval/tree/09dec129dd5756447227239b3e5b47e543c2e0fd/inference). Clone that repository separately and run the following commands from its `inference/` directory. Set the model and data paths in the selected script before running it.

#### Inference with PyTorch

```bash
bash scripts/inference_torch.sh
```

#### Inference with vLLM (recommended)

```bash
bash scripts/run_generation_vllm.sh
```

### Evaluation

#### Data Format 
**🛎️ Please prepare the inference results of the model in the following format and use them for the next evaluation step.**

(1) Folder Structure
Place the data in the following folder structure, each file corresponds to the test results of each language. 
```bash 
\evaluate_model_name 
  - CPP.jsonl
  - Python.jsonl
  - Java.jsonl
  ...
```
From the upstream McEval checkout's `inference/` directory, use [`split_result.py`](https://github.com/MCEVAL/McEval/blob/09dec129dd5756447227239b3e5b47e543c2e0fd/inference/split_result.py) to split the results. Create the output directory first.
```bash 
mkdir -p "$SAVE_DIR"
python split_result.py --split_file "$INFERENCE_RESULT" --save_dir "$SAVE_DIR"
```

(2) File Format 
Each line in the file for each test language has the following format.
The *raw_generation* field is the generated code.
More examples can be found in [evaluation data format examples](https://github.com/MCEVAL/McEval/tree/09dec129dd5756447227239b3e5b47e543c2e0fd/examples/evaluate)
```bash 
{
    "task_id": "Lang/1",
    "prompt": "",
    "canonical_solution": "",
    "test": "",
    "entry_point": "",
    "signature": "",
    "docstring": "",
    "instruction": "",
    "raw_generation": ["<Generated Code>"]
}
```


#### Evaluate Generation Task
Return to the Qwen3-Coder checkout root and run the bundled evaluator. Set the result and output paths in `eval_generation.sh` first.

```bash
cd qwencoder-eval/instruct/McEval/eval
bash scripts/eval_generation.sh
```

<!-- ## Mcoder
We have open-sourced the code for [Mcoder](Mcoder/) training, including [CodeQwen1.5](https://github.com/QwenLM/CodeQwen1.5) and [DeepSeek-Coder](https://github.com/deepseek-ai/deepseek-coder) as base models.

We will make the model weights of Mcoder available for download soon. -->


<!-- ## More Examples
More examples could be found in [Examples](docs/Examples.md)

## License
This code repository is licensed under the [the MIT License](LICENSE-CODE). The use of McEval data is subject to the [CC-BY-SA-4.0](LICENSE-DATA). -->

<!-- ## Citation
If you find our work helpful, please use the following citations.
```bibtext
@article{mceval,
  title={McEval: Massively Multilingual Code Evaluation},
  author={Chai, Linzheng and Liu, Shukai and Yang, Jian and Yin, Yuwei and Jin, Ke and Liu, Jiaheng and Sun, Tao and Zhang, Ge and Ren, Changyu and Guo, Hongcheng and others},
  journal={arXiv e-prints},
  pages={arXiv--2406},
  year={2024}
}
``` -->


<!-- ## Contact  -->



