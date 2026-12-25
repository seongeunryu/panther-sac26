from panther.config import get_args
from panther.cv import run_cross_validation
from panther.utils import get_device, get_logger, set_random_seeds


def main():
    args = get_args()
    logger = get_logger()
    set_random_seeds(args.seed)
    device = get_device(args.gpu_index)

    logger.info("Model: %s | Dataset: %s | KGE: %s (d=%d) | device: %s",
                args.model, args.dataset, args.kge, args.embed_size, device)
    logger.info("lr %g, wd %g, batch %d, epochs %d, heads %d, layers %d, dropout %.2f",
                args.learning_rate, args.weight_decay, args.batch_size, args.num_epochs,
                args.num_head, args.num_layer, args.dropout)
    run_cross_validation(args, device)


if __name__ == "__main__":
    main()
