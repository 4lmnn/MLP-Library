namespace LibNeuronalNetwork;

public partial class Tensor {
  static public Tensor MatMul(Tensor a, Tensor b) {
    if (a.Rank != 2 || b.Rank != 2)  
      throw new ArgumentOutOfRangeException(a.Rank != 2 ? "x" : "w");

    int rowA = a.Shape[0], colA = a.Shape[1];
    int rowB = b.Shape[0], colB = b.Shape[1];

    if (colA != rowB) 
      throw new ArgumentOutOfRangeException("x != w");

    float[] newData = new float[rowA * colB];
    for (int i = 0; i < rowA; i++) {
      for (int j = 0; j < colB; j++) {
        float sum = 0f;
        for (int k = 0; k < colA; k++) {
          sum += a[i, k] * b[k, j]; 
        }
        newData[(i * colB) + j] = sum;
      }
    }
    return new Tensor(newData, new int[] { rowA, colB });
  }
  
  static public Tensor Add(Tensor a, Tensor b) {
    if (a.Rank != 2 || b.Rank != 2) 
      throw new Exception("No");

    if (a.Shape[0] != b.Shape[0] || a.Shape[1] != b.Shape[1])  
      throw new Exception("");
    
    int rows = a.Shape[0], cols = a.Shape[1];
    // Literalmente tienen ese mismo tamano 
    float[] newData = new float[a.Size];
    for (int i = 0; i < rows; i++) {
      for (int j = 0; j < cols; j++) {
        newData[(i * cols) + j] = a[i, j] + b[i, j];
      }
    }
    return new Tensor(newData, new int[] { rows, cols });
  }

  static public Tensor Sub(Tensor a, Tensor b) {
    if (a.Rank != 2 || b.Rank != 2) 
      throw new Exception("No");

    if (a.Shape[0] != b.Shape[0] || a.Shape[1] != b.Shape[1])  
      throw new Exception("");
    
    int rows = a.Shape[0], cols = a.Shape[1];
    // Literalmente tienen ese mismo tamano 
    float[] newData = new float[a.Size];
    for (int i = 0; i < rows; i++) {
      for (int j = 0; j < cols; j++) {
        newData[(i * cols) + j] = a[i, j] - b[i, j];
      }
    }
    return new Tensor(newData, new int[] { rows, cols });
  } 
  
  private int GetPhysicalIndex(int flatIndex) {
    int physicalIndex = this.offset;
    for (int i = this.Rank - 1; i >= 0; i--) {
      physicalIndex += (flatIndex % this.shape[i]) * this.strides[i];
      flatIndex /= shape[i];
    }
    return physicalIndex;
  }

  public Tensor Map(Func<float, float> func) {
    float[] newData = new float[this.Size];

    if (this.IsContiguous) {
      for (int i = 0; i < this.Size; i++) {
        newData[i] = func(this.data[i + this.offset]);
      }
    }
    else {
      for (int i = 0; i < this.Size; i++) {
        int physicalIndex = GetPhysicalIndex(i);
        newData[i] = func(this.data[physicalIndex]);
      }
    }
    return new Tensor(newData, this.shape.ToArray());
  }

  public Tensor Contiguous() {
    if (this.IsContiguous) {
      return this;
    }
    return Map(a => a);
  }

  public Tensor Scale(float scale) => Map(a => a * scale);
}
