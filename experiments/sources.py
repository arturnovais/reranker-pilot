"""Public sources on the Hugging Face Hub, each fixed at the revision that gives the data of the paper."""

from pathlib import Path

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download

REVISIONS = {
    "arturmatos/regulation-br": "f9dad85d0b342b7c01c599a5ea19fb9773f19cae",
    "arturmatos/generated-triplets-final": "5eb4d644e1a90f7838894657e99bd168d76968d0",
    "arturmatos/msmarco-br": "51e4bec6d1f77b045eae96e34f3121ac59008651",
    "MTEB-BR/juristcu-reranking": "c4f509abca35cc56d283b4f55a37a2aaeea30305",
    "MTEB-BR/quati-reranking": "5d44a0e1baa8a429e7519072b72ab7b98cad3825",
    "ufca-llms/normas-tcu": "c9d4b0790eee3ee6db817e481b4e1d12119dc6af",
    "LeandroRibeiro/NormasTCU": "98b188f3c38fd8b639149f1fc7bfee9f7ff27bf9",
    "ufca-llms/Ulysses-RFCorpus": "9aab8497c9ac50dbce246d5bf1647c69d7dc5b10",
    "ufca-llms/BR-TaxQA": "9261948c5645deb80444731f8fd276be3862835c",
    "maastrichtlawtech/bsard": "f3ca6a396a47c4a3afd26b766b5abc0a56bb4205",
    "unicamp-dl/mmarco": "6d039c4638c0ba3e46a9cb7b498b145e7edc6230",
    "BeIR/scifact": "b3b5335604bf5ee3c4447671af975ea25143d4f5",
    "BeIR/scifact-qrels": "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    "BeIR/trec-covid": "7e16fde3016c639c7f856e803f4bab92645562c4",
    "BeIR/trec-covid-qrels": "532ac68ee6756ac22c9346eebf65bd3c6a042e10",
    "BeIR/nfcorpus": "b5026a0e96e8a7ac4f95f482a596389289d46269",
    "BeIR/nfcorpus-qrels": "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
    "BeIR/webis-touche2020": "7ebed360c2743a0024cb96a404eb89e27c931ebc",
    "BeIR/webis-touche2020-qrels": "dea3c4c7339f61c3e1abc42b9bdbf337b115aa97",
    "BeIR/fiqa": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
    "BeIR/fiqa-qrels": "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
    "BeIR/nq": "b7253e6c379163d024ddb1d6948152a91a2e3b46",
    "BeIR/nq-qrels": "519acd4e48bb3e5da22b2b888ce36c614f4f2bc9",
    "BeIR/quora": "54934c6ffc800b0928b057f047315b5d1a1d71d8",
    "BeIR/quora-qrels": "7906857d63e4b4d41fd16c954c929c3ff3c580d9",
    "BeIR/arguana": "9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f",
    "BeIR/arguana-qrels": "ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7",
    "BeIR/dbpedia-entity": "6029bd92b4a912ce92b2b0972999e297f76dbcbc",
    "BeIR/dbpedia-entity-qrels": "c81f61ac54bbd5f162f9dc6ad36e236e2aeb8d82",
    "BeIR/scidocs": "acebceec772628c6679d76d6cff30ad517d17f4e",
    "BeIR/scidocs-qrels": "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
    "mteb/cqadupstack-english": "fa6afc4ce926dafd42b7b7c0a19ae40c4632d895",
    "mteb/cqadupstack-physics": "9c2faaa08d173bccf24e1cc3fc1e39bf3caea961",
    "mteb/cqadupstack-gaming": "1c9769860b1d666aae049c6ba60d76ecb244253e",
    "mteb/cqadupstack-unix": "3197b09145642430d9db451fcdc1e1987e54d74c",
    "mteb/cqadupstack-webmasters": "c691d4af16c19a79df7ee93bfbd12cc186a5bc92",
    # BRIGHT corrected some of its labels in November 2026; the paper uses the labels published before that.
    "xlangai/BRIGHT": "3066d29c9651a576c8aba4832d249807b181ecae",
}


def hub_file(repository: str, file: str) -> Path:
    return Path(hf_hub_download(repository, file, repo_type="dataset", revision=REVISIONS[repository]))


def hub_table(repository: str, *configuration: str, split: str) -> Dataset:
    return load_dataset(repository, *configuration, split=split, revision=REVISIONS[repository])
