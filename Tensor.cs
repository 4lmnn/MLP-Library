namespace LibNeuronalNetwork; 

// Partial hace que pueda dividir mi clase en varios archivos sin problemas 
// readonly hace que esos parametros solo puedan modificarse en un constructor
public partial class Tensor {
  private readonly float[] data;   // Todos los datos del array contiguo
  private readonly int[] shape;    // Dimensiones y tamano de estas
  private readonly int[] strides;  // Como debo recorrer mi array
  private readonly int offset;     // Donde empiezo a recorrer mi array
  
  #region Porque => shape.Length y no asignarlo en mi constructor
  // En C# .Length esta guardado en una cabecera en memoria, no se usa un bucle 
  // para contar los elementos, asi que no hay problema, es todavia contraproducente
  // porque tengo que guardar mi variable en una direccion de memoria, variable que 
  // termina siendo redundante 
  #endregion
  public int Rank => shape.Length;  // Cantidad de dimensiones 
  public int Size { get; }  // Cantidad de elementos 
  public bool IsContiguous { get; }  // Hay saltos en memoria cuando recorres este array?
  public ReadOnlySpan<int> Shape => shape;  // Permite leer shape a todo mundo sin que se pueda modificar

  public Tensor(float[] data, int[] shape, int offset = 0) {
    // Validamos que no haya valores null 
    if (data == null || shape == null)  
      throw new ArgumentNullException(data == null ? "data" : "shape");

    this.data = data;
    this.shape = shape;
    this.offset = offset;

    int dimensions = shape.Length;
    this.strides = new int[dimensions];
    
    this.Size = GetSize(this.shape);

    // Comprobamos que offset este dentro del rango (esto comprueba 0D)
    if (offset < 0 || offset + this.Size > data.Length)
      throw new Exception("offset");
    
    if (dimensions > 0) { 
      // Strides[i] se consigue multiplicando mi elementro trasero strides(i + 1)
      // por shape(i + 1) 
      this.strides[^1] = 1; // Siempre sera uno y meter una comprobacion no tiene sentido
      for (int i = dimensions - 2; 0 <= i; i--){  
        this.strides[i] = this.strides[i + 1] * this.shape[i + 1];
      }
    }
    this.IsContiguous = true;
  }

  private Tensor(float[] data, int[] shape, int[] strides, int offset) {
    this.data    = data;
    this.shape   = shape;
    this.strides = strides;
    this.offset  = offset;
    this.Size    = GetSize(this.shape);
    this.IsContiguous = CheckContiguous(this.shape, this.strides);
  }
  
  public float GetItem() {
    if (shape.Length != 0)
      throw new InvalidOperationException("Array");
    return data[offset];
  }

  public float this[int i] {
    get {
      if (shape.Length != 1)
        throw new Exception("El numero de parametros usados y las dimensiones de tu tensor deben coincidir");
      if (i < 0 || i >= shape[0])
        throw new ArgumentOutOfRangeException("i");

      return data[offset + (i * strides[0])];
    }
    set {
      if (shape.Length != 1)
        throw new Exception("El numero de parametros usados y las dimensiones de tu tensor deben coincidir");
      if (i < 0 || i >= shape[0])
        throw new ArgumentOutOfRangeException("i");

      data[offset + (i * strides[0])] = value;
    }
  }

  public float this[int row, int col] {
    get {
      if (shape.Length != 2)
        throw new Exception("El numero de parametros usados y las dimensiones de tu tensor deben coincidir");
      if (row < 0 || row >= shape[0])
        throw new ArgumentOutOfRangeException("row");
      if (col < 0 || col >= shape[1])
        throw new ArgumentOutOfRangeException("col");
      
      return data[offset + (row * strides[0] + (col * strides[1]))];
    }
    set {
      if (shape.Length != 2)
        throw new Exception("El numero de parametros usados y las dimensiones de tu tensor deben coincidir");
      if (row < 0 || row >= shape[0]) 
        throw new ArgumentOutOfRangeException("row");
      if (col < 0 || col >= shape[1]) 
        throw new ArgumentOutOfRangeException("col");

      data[offset + (row * strides[0] + (col * strides[1]))] = value;
    }
  }

  // Solo queria poder acceder sin miedo a tener errores 
  public int GetLength(int dimension){
    if (dimension >= shape.Length || dimension < 0)  
      throw new ArgumentOutOfRangeException("dimension");
    return shape[dimension]; 
  }
 
  // Nada nuevo solo no reutilizo codigo 
  private static int GetSize(int[] shape) {
    int totalElements = 1;
    for (int i = 0; i < shape.Length; i++) {
      if (shape[i] <= 0) 
        throw new Exception($"dimension[{i}]");
      totalElements *= shape[i];
    }
    return totalElements;
  }
  // No es tan dificil, uso la misma logica con la cual construi strides y ahora
  // solo comparo expectedStride con strides que me entregan, en dado caso de no
  // estar iguales es porque este array no es contiguo 
  private static bool CheckContiguous(int[] shape, int[] strides) {
    int expectedStride = 1;

    for (int i = shape.Length - 1; 0 <= i; i--) {
      if (shape[i] == 1)
        continue;
      if (strides[i] != expectedStride) 
        return false;
      expectedStride *= shape[i];
    }
    return true;
  }

  public float[] ToArray() {
    float[] result = new float[this.Size];
    if (this.IsContiguous) {
      Array.Copy(this.data, this.offset, result, 0, this.Size);
    } else {
      for (int i = 0; i < this.Size; i++) {
        result[i] = this.data[GetPhysicalIndex(i)];
      }
    }
    return result;
  }
}
