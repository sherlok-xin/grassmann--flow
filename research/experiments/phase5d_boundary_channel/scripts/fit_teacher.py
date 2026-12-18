from channel import *

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--max-hours',type=float,required=True)
    p.add_argument('--task',choices=('smol','samsum'),required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    setup(a.gpu)
    with budget.Budget(os.environ['P5C_JOB'],a.gpu,a.max_hours) as guard:
        folder=OUT/os.environ['P5C_JOB'];folder.mkdir(exist_ok=False)
        train(a.task,folder,guard,a.smoke)
