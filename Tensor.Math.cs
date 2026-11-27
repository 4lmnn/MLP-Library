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
      int currentI = i * a.strides[0] + a.offset;
      for (int j = 0; j < colB; j++) {
        float sum = 0f;
        int currentJ = j * b.strides[1] + b.offset;
        for (int k = 0; k < colA; k++) {
          #region Porque no acceder con a[i, k]
          // Mis metodos comprueban muchas cosas antes de poder regresar
          // algun resultado, en este caso que se que jamas me pasare de 
          // los limites o que las columnas estan mal puedo optar por poner
          // directamente ese calculo aqui, pasa eso mismo con currentJ
          // Formula original:
          // data[offset + (row * strides[0] + (col * strides[1]))]
          #endregion
          // Las variables currentI y currentJ se calculan afuera porque no cambian
          // en otras palabras no es necesario recalcularlas en cada iteracion de 'k'
          sum += a.data[currentI + (k * a.strides[1])] * b.data[(k * b.strides[0]) + currentJ];
        }
        newData[(i * colB) + j] = sum;
      }
    }
    return new Tensor(newData, new int[] { rowA, colB });
  }

  static public Tensor Add(Tensor a, Tensor b) => Zip(a, b, (x, y) => x + y);

  static public Tensor Sub(Tensor a, Tensor b) => Zip(a, b, (x, y) => x - y);

  static public Tensor Mul(Tensor a, Tensor b) => Zip(a, b, (x, y) => x * y);
  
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

  private static Tensor Zip(Tensor a, Tensor b, Func<float, float, float> func) {
    if (a.Rank != b.Rank) {
      throw new Exception("");
    }
    
    for (int i = 0; i  < a.Shape.Length; i++) {
      if (a.Shape[i] != b.Shape[i]) {
        throw new Exception("");
      }
    }
    
    float[] newData = new float[a.Size];

    if (a.IsContiguous && b.IsContiguous) {
      for (int i = 0; i < a.Size; i++) {
        newData[i] = func(a.data[i + a.offset], b.data[i + b.offset]);
      }
    }
    else {
      for (int i = 0; i < a.Size; i++) {
        int physicalIndexA = a.GetPhysicalIndex(i);
        int physicalIndexB = b.GetPhysicalIndex(i);
        newData[i] = func(a.data[physicalIndexA], b.data[physicalIndexB]);
      }
    }
    return new Tensor(newData, a.Shape.ToArray());
  }
}
