namespace LibNeuronalNetwork;

public class newLayer {
  private TypeActivation activation;
  private Tensor weights;
  private Tensor outputs;
  private Tensor inputs;
  private Tensor biases;
  private Tensor sums;

// Implementar vista de data
  internal Tensor Weights => this.weights;
  internal Tensor Biases => this.biases;
  public int InputSize => this.weights.Shape[0]; 
  public int OutputSize => this.weights.Shape[1];
  
  internal TypeActivation Activation => this.activation;
  private Func<float, float> Activate;
  private Func<float, float> Derive;

  public newLayer(int inputSize, int outputSize, TypeActivation activation, int? seed = null) {
    this.biases = new Tensor(new float[outputSize], new int[] {1, outputSize});
    this.activation = activation;
    Random rng = seed.HasValue ? new Random(seed.Value) : Random.Shared;  
    float lim = 0.0f;

    switch(activation) {
      case TypeActivation.Sigmoide:
        lim = (float) Math.Sqrt(6.0 / (inputSize + outputSize));
        break;
      case TypeActivation.ReLU:
        lim = (float) Math.Sqrt(6.0f / inputSize);
        break;
      case TypeActivation.Tanh:
        lim = (float) Math.Sqrt(6.0 / (inputSize + outputSize));
        break;
      case TypeActivation.Linear:
        lim = (float) Math.Sqrt(2.0 / inputSize);
        break;
    }

    SetActivation(activation);
    
    float[] randomWeights = new float[inputSize * outputSize];

    for (int i = 0; i < inputSize * outputSize; i++) {
      randomWeights[i] = (float) (rng.NextDouble() * 2.0 - 1.0) * lim;
    }
    this.weights = new Tensor(randomWeights, new int[]{inputSize, outputSize});
  }

  internal newLayer(Tensor W, Tensor B, TypeActivation activation) {
    this.weights = W;
    this.biases = B;
    this.activation = activation;
    SetActivation(activation);
  }

  public Tensor Backpropagation(Tensor error, float alfa){
    Tensor deriveZ = this.outputs.Map(this.Derive);
    Tensor delta = Tensor.Mul(error, deriveZ);
    
    Tensor backError = Tensor.MatMul(delta, this.weights.Transpose());
    Tensor dWeights = Tensor.MatMul(this.inputs.Transpose(), delta);
    
    this.weights = Tensor.Sub(this.weights, dWeights.Scale(alfa));
    this.biases = Tensor.Sub(this.biases, delta.Scale(alfa));
    return backError;
  }

  public Tensor Forward(Tensor inputs) {
    this.inputs = inputs;
    Tensor weightsXinputs = Tensor.MatMul(this.inputs, this.weights);
    Tensor sums = Tensor.Add(weightsXinputs, this.biases);
    Tensor outputs = sums.Map(Activate);
    this.sums = sums;
    this.outputs = outputs;
    return outputs;
  }

  private void SetActivation(TypeActivation activation) {
    switch(activation) {
      case TypeActivation.Sigmoide:
          this.Activate = z => (float)(1.0 / (1.0 + Math.Exp(-z)));
          this.Derive = y => y * (1f - y);
          break;
      case TypeActivation.ReLU:
          this.Activate = z => z > 0f ? z : 0.0f;
          this.Derive = z => z > 0f ? 1.0f : 0.0f;
          break;
      case TypeActivation.Tanh:
          this.Activate = z => (float) Math.Tanh(z);
          this.Derive = y => 1.0f - (y * y);
          break;
      case TypeActivation.Linear:
          this.Activate = z => z;
          this.Derive = z => 1.0f;
          break;
    }
  }
}
