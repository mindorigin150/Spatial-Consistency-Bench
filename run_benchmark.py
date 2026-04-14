#!/scratch/by2593/miniconda3/envs/bagel/bin/python
#SBATCH --job-name=bench
#SBATCH --nodes=1
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128GB
#SBATCH --time=3:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=1501454486@qq.com
#SBATCH --account=torch_pr_53_tandon_advanced


"""保持向后兼容的统一评测入口脚本。

实际逻辑已经迁移到包 ``spatial_eval_toolkit.cli`` 中，这里只是一个薄封装。
"""

from spatial_eval_toolkit.cli import main


if __name__ == "__main__":
    main()
