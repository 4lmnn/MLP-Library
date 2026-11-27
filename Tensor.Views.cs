namespace LibNeuronalNetwork;

public partial class Tensor {

  public Tensor Transpose(int dim0, int dim1){
    if (dim0 < 0 || dim0 >= this.Rank)
      throw new ArgumentOutOfRangeException("dim0");
    if (dim1 < 0 || dim1 >= this.Rank)
      throw new ArgumentOutOfRangeException("dim1");

    int[] shapeTrans = (int[])this.shape.Clone();
    int[] stridesTrans = (int[])this.strides.Clone();

    (shapeTrans[dim0], shapeTrans[dim1]) = (shapeTrans[dim1], shapeTrans[dim0]);
    (stridesTrans[dim0], stridesTrans[dim1]) = (stridesTrans[dim1], stridesTrans[dim0]);

    return new Tensor(this.data, shapeTrans, stridesTrans, offset);
  }

  public Tensor Transpose() {
    if (Rank == 2) 
      return Transpose(0, 1);
    throw new InvalidOperationException("Rank");
  }
}
