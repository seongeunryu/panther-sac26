import argparse


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PANther")

    # device
    parser.add_argument("--gpu_index", type=int, default=0, help="GPU index.")

    # model
    parser.add_argument("--model", type=str, default="PANther", choices=["PANther", "PANther-PKG", "PANther-CPA"],
                        help="PANther-PKG: w/o political KGs, PANther-CPA: w/o cross-party attention")
    parser.add_argument("--embed_size", type=int, default=512, help="Word / knowledge embedding size (d).")
    parser.add_argument("--num_layer", type=int, default=1, help="Number of transformer encoder layers per level.")
    parser.add_argument("--num_head", type=int, default=4, help="Number of attention heads (h).")
    parser.add_argument("--d_hid", type=int, default=128, help="Hidden dimension of the position-wise FFN.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout probability.")

    # knowledge
    parser.add_argument("--kge", type=str, default="CompoundE", help="KGE method (TransE, RotatE, HAKE, CompoundE)")
    parser.add_argument("--kg_path", type=str, default="./pre-trained", help="Directory of pre-trained KG embeddings.")
    parser.add_argument("--common_kg", type=str, default="YAGO", help="Name of the common-sense KG.")

    # data
    parser.add_argument("--dataset", type=str, default="SEMEVAL", choices=["SEMEVAL", "ALLSIDES-S", "ALLSIDES-L"])
    parser.add_argument("--data_path", type=str, default="./data", help="Directory of news article datasets.")
    parser.add_argument("--max_sentence", type=int, default=20, help="Maximum number of sentences per article.")
    parser.add_argument("--max_words", type=int, default=40, help="Maximum number of words per sentence (K).")
    parser.add_argument("--use_aug", action="store_true", help="Use augmented articles for training.")
    parser.add_argument("--k_folds", type=int, default=10, help="Number of folds for cross validation.")

    # optimization
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-2, help="L2 regularization (lambda in Eq. 1).")
    parser.add_argument("--lr_patience", type=int, default=5, help="Patience of ReduceLROnPlateau.")
    parser.add_argument("--max_grad_norm", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=1)

    # outputs
    parser.add_argument("--save_model", action="store_true", help="Save the best model of each fold.")
    parser.add_argument("--model_dir", type=str, default="./checkpoints")
    return parser


def get_args(argv=None):
    return get_parser().parse_args(argv)
