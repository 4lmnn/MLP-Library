namespace LibNeuronalNetwork;

public class NewNeuralNetwork {
  private List<newLayer> layers = new List<newLayer>();
  private float alfa;
  internal float Alfa => this.alfa;
  internal IReadOnlyList<newLayer> Layers => this.layers;

  public NewNeuralNetwork (float alfa) {
    this.alfa = alfa;
  }

  public NewNeuralNetwork Add(params newLayer[] newLayers) {
    foreach (newLayer layer in newLayers) {
      if (layers.Count > 0) {
        if (this.layers[this.layers.Count - 1].OutputSize != layer.InputSize) {
          throw new ArgumentException("");
        }
      } 
      this.layers.Add(layer);
    } 
    return this;
  }

  public Tensor Forward(Tensor inputs) {
    Tensor current = inputs.Contiguous();
    foreach (var layer in layers) {
      current = layer.Forward(current);
    }
    return current;
  }

  public void Train(Tensor inputs, Tensor yReal) {
    Tensor yPred = Forward(inputs);

    Tensor error = Tensor.Sub(yPred, yReal);

    for(int i = layers.Count - 1; i >= 0; i--) {
      error = layers[i].Backpropagation(error, this.alfa);
    }
  }
}
